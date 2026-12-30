"""TASK-0258 Amendment-001 v2 atomic filesystem publication primitives.

Self-contained, no-clobber atomic publication helpers used by the candidate,
failure, result, and run-history-registry transactions. These implement the
spec's publication discipline: write to a private stage, fsync, publish with a
no-clobber same-filesystem rename, then fsync the parent directory.
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import os
import secrets
import stat
import sys
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path, PurePosixPath
from typing import Iterator

from app.analysis.task0258_module_a_v2 import compact_canonical_json, is_safe_slug

_LOCK_CAPABILITY = object()
_LOCK_IDENTITY_SUFFIX = ".identity"
_LOCK_IDENTITY_XATTR_PREFIX = "user.agu.task0258.lock."
_ACTIVE_FLOCKS: ContextVar[dict[str, "FlockHandle"]] = ContextVar("task0258_active_flocks", default={})

_LIBC = ctypes.CDLL(None, use_errno=True)
_FSETXATTR = getattr(_LIBC, "fsetxattr", None)
_FGETXATTR = getattr(_LIBC, "fgetxattr", None)
if _FSETXATTR is not None and _FGETXATTR is not None:
    if sys.platform == "darwin":
        _FSETXATTR.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
        _FGETXATTR.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_int,
        ]
    else:
        _FSETXATTR.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _FGETXATTR.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
    _FSETXATTR.restype = ctypes.c_int
    _FGETXATTR.restype = ctypes.c_ssize_t


class FlockHandle:
    """Process-local capability for a currently-held fixed-path flock."""

    __slots__ = (
        "_capability",
        "_fd",
        "_path",
        "_parent_identity",
        "_leaf_identity",
        "_anchor_identity",
        "_sealed",
    )

    def __setattr__(self, name: str, value: object) -> None:
        if name == "_sealed" and hasattr(self, "_sealed"):
            raise AttributeError("FlockHandle seal state is immutable")
        if getattr(self, "_sealed", False) and name in {
            "_capability",
            "_fd",
            "_path",
            "_parent_identity",
            "_leaf_identity",
            "_anchor_identity",
        }:
            raise AttributeError("FlockHandle fields are immutable")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if name in {
            "_capability",
            "_fd",
            "_path",
            "_parent_identity",
            "_leaf_identity",
            "_anchor_identity",
            "_sealed",
        } and hasattr(self, name):
            raise AttributeError("FlockHandle fields are immutable")
        object.__delattr__(self, name)

    def __init__(
        self,
        path: Path,
        fd: int,
        capability: object,
        *,
        parent_identity: tuple[int, int],
        leaf_identity: tuple[int, int],
        anchor_identity: tuple[int, int],
    ) -> None:
        if capability is not _LOCK_CAPABILITY:
            raise TypeError("FlockHandle must be created by exclusive_flock")
        object.__setattr__(self, "_capability", capability)
        object.__setattr__(self, "_fd", fd)
        object.__setattr__(self, "_path", Path(path))
        object.__setattr__(self, "_parent_identity", parent_identity)
        object.__setattr__(self, "_leaf_identity", leaf_identity)
        object.__setattr__(self, "_anchor_identity", anchor_identity)
        object.__setattr__(self, "_sealed", True)

    def assert_held(self, path: Path, *, directory_fd: int | None = None) -> None:
        if self._capability is not _LOCK_CAPABILITY or self._fd < 0 or _lock_key(self._path) != _lock_key(path):
            raise ValueError("the supplied lock handle does not hold the required path")
        try:
            leaf_stat = os.fstat(self._fd)
            if (
                (leaf_stat.st_dev, leaf_stat.st_ino) != self._leaf_identity
                or self._anchor_identity != self._leaf_identity
                or not stat.S_ISREG(leaf_stat.st_mode)
            ):
                raise ValueError("the supplied lock handle leaf identity drifted")
            if directory_fd is not None:
                _assert_directory_path_matches_fd(Path(path).parent, directory_fd, label="lock parent")
                directory_stat = os.fstat(directory_fd)
                if (directory_stat.st_dev, directory_stat.st_ino) != self._parent_identity:
                    raise ValueError("the supplied directory descriptor is not the lock parent")
                parent_fd = directory_fd
                owns_parent_fd = False
            else:
                parent_fd = _open_existing_directory_no_follow(Path(path).parent)
                owns_parent_fd = True
                parent_stat = os.fstat(parent_fd)
                if (parent_stat.st_dev, parent_stat.st_ino) != self._parent_identity:
                    raise ValueError("the supplied lock handle path parent identity drifted")
            try:
                current_stat = os.stat(Path(path).name, dir_fd=parent_fd, follow_symlinks=False)
                if (
                    not stat.S_ISREG(current_stat.st_mode)
                    or (current_stat.st_dev, current_stat.st_ino) != self._leaf_identity
                ):
                    raise ValueError("the supplied lock handle path leaf identity drifted")
                _assert_lock_identity_at(parent_fd, Path(path).name, self._leaf_identity)
            finally:
                if owns_parent_fd:
                    os.close(parent_fd)
        except OSError as exc:
            raise ValueError("the supplied lock handle is no longer active") from exc

    def _invalidate(self) -> None:
        object.__setattr__(self, "_fd", -1)


def _lock_key(path: Path) -> str:
    return os.path.normpath(os.fspath(Path(path)))


def active_flock(path: Path) -> FlockHandle | None:
    """Return the current context's verified handle for ``path``, if any."""
    handle = _ACTIVE_FLOCKS.get().get(_lock_key(path))
    if handle is not None:
        handle.assert_held(path)
    return handle


def _absolute_path_components(path: Path) -> tuple[str, ...]:
    absolute = os.path.abspath(os.fspath(Path(path)))
    if not absolute.startswith(os.sep):
        raise ValueError("filesystem path is not absolute")
    return tuple(component for component in absolute.split(os.sep)[1:] if component)


def _directory_open_flags() -> int:
    try:
        directory = os.O_DIRECTORY
        no_follow = os.O_NOFOLLOW
    except AttributeError as exc:
        raise OSError(errno.ENOTSUP, "platform lacks required directory no-follow flags") from exc
    return os.O_RDONLY | directory | no_follow | getattr(os, "O_CLOEXEC", 0)


def _open_existing_directory_no_follow(path: Path) -> int:
    """Open every directory component with O_NOFOLLOW and retain the leaf fd."""
    fd = os.open(os.sep, _directory_open_flags())
    try:
        for component in _absolute_path_components(path):
            next_fd = os.open(component, _directory_open_flags(), dir_fd=fd)
            os.close(fd)
            fd = next_fd
        return fd
    except BaseException:
        os.close(fd)
        raise


def _assert_directory_path_matches_fd(path: Path, directory_fd: int, *, label: str) -> None:
    """Reject a pathname that no longer resolves to an already-open directory."""
    try:
        current_fd = _open_existing_directory_no_follow(Path(path))
    except OSError as exc:
        raise ValueError(f"{label} path cannot be reopened without following links") from exc
    try:
        expected = os.fstat(directory_fd)
        actual = os.fstat(current_fd)
        if (expected.st_dev, expected.st_ino) != (actual.st_dev, actual.st_ino):
            raise ValueError(f"{label} path no longer names the locked directory")
    finally:
        os.close(current_fd)


def _ensure_directory_no_follow(path: Path, *, mode: int = 0o700) -> None:
    """Create missing directories through descriptor-relative no-follow opens."""
    fd = os.open(os.sep, _directory_open_flags())
    try:
        for component in _absolute_path_components(path):
            try:
                next_fd = os.open(component, _directory_open_flags(), dir_fd=fd)
            except FileNotFoundError:
                try:
                    os.mkdir(component, mode, dir_fd=fd)
                except FileExistsError:
                    pass
                next_fd = os.open(component, _directory_open_flags(), dir_fd=fd)
            os.close(fd)
            fd = next_fd
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise ValueError(f"directory path cannot be opened without following links: {path}") from exc
        raise
    finally:
        os.close(fd)


def _open_leaf_no_follow(path: Path, flags: int, mode: int = 0) -> int:
    path = Path(path)
    if not path.name or path.name in {".", ".."}:
        raise ValueError("filesystem leaf name is invalid")
    try:
        parent_fd = _open_existing_directory_no_follow(path.parent)
    except OSError as exc:
        raise ValueError(f"filesystem parent cannot be opened without following links: {path.parent}") from exc
    try:
        return os.open(path.name, flags, mode, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _stat_snapshot(file_stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_size,
        getattr(file_stat, "st_mtime_ns", 0),
        getattr(file_stat, "st_ctime_ns", 0),
    )


def fsync_dir(path: Path) -> None:
    """fsync a directory by its no-follow opened descriptor."""
    fd = _open_existing_directory_no_follow(Path(path))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def _hold_exclusive_flock(
    path: Path,
    fd: int,
    *,
    parent_identity: tuple[int, int],
    directory_fd: int,
) -> Iterator[FlockHandle]:
    handle: FlockHandle | None = None
    try:
        leaf_stat = os.fstat(fd)
        handle = FlockHandle(
            path,
            fd,
            _LOCK_CAPABILITY,
            parent_identity=parent_identity,
            leaf_identity=(leaf_stat.st_dev, leaf_stat.st_ino),
            anchor_identity=(leaf_stat.st_dev, leaf_stat.st_ino),
        )
        if not stat.S_ISREG(leaf_stat.st_mode):
            raise ValueError(f"lock path is not a regular file: {path}")
        fcntl.flock(fd, fcntl.LOCK_EX)
        held_leaf_stat = os.fstat(fd)
        held_leaf_identity = (held_leaf_stat.st_dev, held_leaf_stat.st_ino)
        if held_leaf_identity != (leaf_stat.st_dev, leaf_stat.st_ino):
            raise ValueError("lock leaf identity changed before flock acquisition")
        directory_stat = os.fstat(directory_fd)
        if (directory_stat.st_dev, directory_stat.st_ino) != parent_identity:
            raise ValueError("lock parent descriptor identity changed before flock acquisition")
        _assert_directory_path_matches_fd(Path(path).parent, directory_fd, label="lock parent")
        _assert_lock_identity_at(directory_fd, Path(path).name, held_leaf_identity)
        current_stat = os.stat(Path(path).name, dir_fd=directory_fd, follow_symlinks=False)
        if not stat.S_ISREG(current_stat.st_mode) or (current_stat.st_dev, current_stat.st_ino) != held_leaf_identity:
            raise ValueError("lock leaf identity changed during flock acquisition")
        active = dict(_ACTIVE_FLOCKS.get())
        active[_lock_key(path)] = handle
        context_token = _ACTIVE_FLOCKS.set(active)
        try:
            yield handle
        finally:
            _ACTIVE_FLOCKS.reset(context_token)
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            if handle is not None:
                handle._invalidate()
            os.close(fd)


def _flock_open_flags() -> int:
    return os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)


def _lock_identity_name(lock_name: str) -> str:
    return f"{lock_name}{_LOCK_IDENTITY_SUFFIX}"


def _lock_identity_bytes(identity: tuple[int, int]) -> bytes:
    device, inode = identity
    if (
        not isinstance(device, int)
        or isinstance(device, bool)
        or device < 0
        or not isinstance(inode, int)
        or isinstance(inode, bool)
        or inode < 0
    ):
        raise ValueError("lock leaf identity is invalid")
    return f"{device}:{inode}\n".encode("ascii")


def _parse_lock_identity(raw: bytes) -> tuple[int, int]:
    if len(raw) > 128 or not raw.endswith(b"\n"):
        raise ValueError("persistent lock identity is malformed")
    try:
        device_raw, inode_raw = raw[:-1].split(b":", 1)
        device = int(device_raw.decode("ascii"), 10)
        inode = int(inode_raw.decode("ascii"), 10)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("persistent lock identity is malformed") from exc
    return device, inode


def _lock_identity_xattr_name(lock_name: str) -> bytes:
    digest = hashlib.sha256(lock_name.encode("utf-8")).hexdigest()
    return f"{_LOCK_IDENTITY_XATTR_PREFIX}{digest}".encode("ascii")


def _read_lock_identity_xattr_at(directory_fd: int, lock_name: str) -> tuple[int, int]:
    if _FGETXATTR is None:
        raise ValueError("persistent lock identity xattrs are unavailable")
    name = _lock_identity_xattr_name(lock_name)
    if sys.platform == "darwin":
        size = _FGETXATTR(directory_fd, name, None, 0, 0, 0)
    else:
        size = _FGETXATTR(directory_fd, name, None, 0)
    if size < 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    if size > 128:
        raise ValueError("persistent lock identity xattr is too large")
    buffer = ctypes.create_string_buffer(size)
    if sys.platform == "darwin":
        actual_size = _FGETXATTR(directory_fd, name, buffer, size, 0, 0)
    else:
        actual_size = _FGETXATTR(directory_fd, name, buffer, size)
    if actual_size < 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    if actual_size != size:
        raise ValueError("persistent lock identity xattr changed during read")
    return _parse_lock_identity(buffer.raw[:actual_size])


def _provision_lock_identity_xattr_at(directory_fd: int, lock_name: str, leaf_identity: tuple[int, int]) -> None:
    if _FSETXATTR is None:
        raise ValueError("persistent lock identity xattrs are unavailable")
    name = _lock_identity_xattr_name(lock_name)
    raw = _lock_identity_bytes(leaf_identity)
    buffer = ctypes.create_string_buffer(raw, len(raw))
    if sys.platform == "darwin":
        result = _FSETXATTR(directory_fd, name, buffer, len(raw), 0, 2)
    else:
        result = _FSETXATTR(directory_fd, name, buffer, len(raw), os.XATTR_CREATE)
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        if _read_lock_identity_xattr_at(directory_fd, lock_name) != leaf_identity:
            raise ValueError("persistent lock leaf does not match its directory identity")
        return
    raise OSError(error_number, os.strerror(error_number))


def _read_lock_identity_at(directory_fd: int, lock_name: str) -> tuple[int, int]:
    identity_fd = os.open(
        _lock_identity_name(lock_name),
        os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
        dir_fd=directory_fd,
    )
    try:
        identity_stat = os.fstat(identity_fd)
        if not stat.S_ISREG(identity_stat.st_mode) or identity_stat.st_size > 128:
            raise ValueError("persistent lock identity is not a bounded regular file")
        raw = os.read(identity_fd, identity_stat.st_size + 1)
        if len(raw) != identity_stat.st_size:
            raise ValueError("persistent lock identity changed during read")
        return _parse_lock_identity(raw)
    finally:
        os.close(identity_fd)


def _assert_lock_identity_at(directory_fd: int, lock_name: str, leaf_identity: tuple[int, int]) -> None:
    try:
        expected = _read_lock_identity_xattr_at(directory_fd, lock_name)
    except OSError as exc:
        missing_xattr_errors = {getattr(errno, "ENODATA", -1), getattr(errno, "ENOATTR", -1)}
        if exc.errno not in missing_xattr_errors:
            raise
        raise ValueError("persistent lock directory identity is missing; refusing unanchored acquisition") from exc
    if expected != leaf_identity:
        raise ValueError("persistent lock leaf does not match its directory identity")
    try:
        sidecar_identity = _read_lock_identity_at(directory_fd, lock_name)
    except FileNotFoundError as exc:
        raise ValueError("persistent lock identity sidecar is missing; refusing unanchored acquisition") from exc
    if sidecar_identity != leaf_identity:
        raise ValueError("persistent lock leaf does not match its persistent identity sidecar")


def _provision_lock_identity_at(directory_fd: int, lock_name: str, leaf_identity: tuple[int, int]) -> None:
    _provision_lock_identity_xattr_at(directory_fd, lock_name, leaf_identity)
    identity_name = _lock_identity_name(lock_name)
    raw = _lock_identity_bytes(leaf_identity)
    try:
        identity_fd = os.open(
            identity_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
            0o600,
            dir_fd=directory_fd,
        )
    except FileExistsError:
        _assert_lock_identity_at(directory_fd, lock_name, leaf_identity)
        return
    try:
        offset = 0
        while offset < len(raw):
            offset += os.write(identity_fd, raw[offset:])
        os.fsync(identity_fd)
    finally:
        os.close(identity_fd)
    os.fsync(directory_fd)


def _provision_lock_file(path: Path) -> None:
    """Create one persistent regular lock file during resource initialization."""
    path = Path(path)
    parent_fd = _open_existing_directory_no_follow(path.parent)
    try:
        try:
            fd = os.open(
                path.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
                0o600,
                dir_fd=parent_fd,
            )
        except FileExistsError:
            current = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
            if not stat.S_ISREG(current.st_mode):
                raise ValueError("persistent lock path is not a regular file")
        else:
            os.close(fd)
        current = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISREG(current.st_mode):
            raise ValueError("persistent lock path is not a regular file")
        _provision_lock_identity_at(parent_fd, path.name, (current.st_dev, current.st_ino))
    finally:
        os.close(parent_fd)


@contextmanager
def exclusive_flock(path: Path) -> Iterator[FlockHandle]:
    """Open and hold a no-follow exclusive flock on a persistent regular file."""
    path = Path(path)
    parent_fd = _open_existing_directory_no_follow(path.parent)
    try:
        parent_stat = os.fstat(parent_fd)
        try:
            current_stat = os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError as exc:
            raise ValueError("persistent lock leaf is missing; refusing to recreate it") from exc
        if not stat.S_ISREG(current_stat.st_mode):
            raise ValueError("persistent lock path is not a regular file")
        _assert_lock_identity_at(parent_fd, path.name, (current_stat.st_dev, current_stat.st_ino))
        try:
            fd = os.open(path.name, _flock_open_flags(), 0o600, dir_fd=parent_fd)
        except FileNotFoundError as exc:
            raise ValueError("persistent lock leaf is missing; refusing to recreate it") from exc
        try:
            leaf_stat = os.fstat(fd)
            _assert_lock_identity_at(parent_fd, path.name, (leaf_stat.st_dev, leaf_stat.st_ino))
        except BaseException:
            os.close(fd)
            raise
        with _hold_exclusive_flock(
            path,
            fd,
            parent_identity=(parent_stat.st_dev, parent_stat.st_ino),
            directory_fd=parent_fd,
        ) as handle:
            yield handle
    finally:
        os.close(parent_fd)


@contextmanager
def exclusive_flock_at(directory_fd: int, lock_name: str, path: Path) -> Iterator[FlockHandle]:
    """Hold a no-follow exclusive flock opened relative to a stable directory FD."""
    _validate_leaf_name(lock_name)
    path = Path(path)
    if path.name != lock_name:
        raise ValueError("lock path leaf does not match the relative lock name")
    _assert_directory_path_matches_fd(path.parent, directory_fd, label="lock parent")
    directory_stat = os.fstat(directory_fd)
    try:
        current_stat = os.stat(lock_name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError as exc:
        raise ValueError("persistent lock leaf is missing; refusing to recreate it") from exc
    if not stat.S_ISREG(current_stat.st_mode):
        raise ValueError("persistent lock path is not a regular file")
    _assert_lock_identity_at(directory_fd, lock_name, (current_stat.st_dev, current_stat.st_ino))
    try:
        fd = os.open(lock_name, _flock_open_flags(), 0o600, dir_fd=directory_fd)
    except FileNotFoundError as exc:
        raise ValueError("persistent lock leaf is missing; refusing to recreate it") from exc
    try:
        leaf_stat = os.fstat(fd)
        _assert_lock_identity_at(directory_fd, lock_name, (leaf_stat.st_dev, leaf_stat.st_ino))
    except BaseException:
        os.close(fd)
        raise
    with _hold_exclusive_flock(
        Path(path),
        fd,
        parent_identity=(directory_stat.st_dev, directory_stat.st_ino),
        directory_fd=directory_fd,
    ) as handle:
        yield handle


def verify_absent(path: Path) -> None:
    """Raise when ``path`` exists (including a dangling symlink)."""
    path = Path(path)
    try:
        parent_fd = _open_existing_directory_no_follow(path.parent)
    except FileNotFoundError:
        return
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise ValueError(f"target parent cannot be opened without following links: {path.parent}") from exc
        raise
    try:
        try:
            os.stat(path.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        raise FileExistsError(f"target already exists: {path}")
    finally:
        os.close(parent_fd)


def read_regular_file_no_follow(path: Path, *, maximum_bytes: int = 16_777_216) -> bytes:
    """Read one bounded regular file through an ``O_NOFOLLOW`` descriptor."""
    path = Path(path)
    if not isinstance(maximum_bytes, int) or isinstance(maximum_bytes, bool) or maximum_bytes < 0:
        raise ValueError("maximum_bytes is invalid")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    try:
        fd = _open_leaf_no_follow(path, flags)
    except OSError as exc:
        raise ValueError(f"regular file cannot be opened without following links: {path}") from exc
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size > maximum_bytes:
            raise ValueError(f"file is not a bounded regular file: {path}")
        remaining = file_stat.st_size
        chunks: list[bytes] = []
        while remaining:
            chunk = os.read(fd, min(1 << 20, remaining))
            if not chunk:
                raise ValueError(f"file ended before its recorded size: {path}")
            chunks.append(chunk)
            remaining -= len(chunk)
        post_read_stat = os.fstat(fd)
        if _stat_snapshot(post_read_stat) != _stat_snapshot(file_stat):
            raise ValueError(f"file changed during bounded read: {path}")
        return b"".join(chunks)
    except OSError as exc:
        raise ValueError(f"regular file cannot be read: {path}") from exc
    finally:
        os.close(fd)


def _verify_no_symlink_ancestors(path: Path) -> None:
    """Reject symlinked path components before a publication transaction."""
    current = Path(path.anchor) if path.is_absolute() else Path()
    for part in path.parts[1:] if path.is_absolute() else path.parts:
        current /= part
        try:
            if current.is_symlink():
                raise ValueError(f"symlinked publication path component: {current}")
        except OSError as exc:
            raise ValueError(f"cannot inspect publication path component: {current}") from exc


def _validate_member_path(relative_path: str) -> None:
    if not isinstance(relative_path, str) or not relative_path or "\\" in relative_path or "//" in relative_path:
        raise ValueError("generation member path must be a non-empty POSIX relative path")
    posix = PurePosixPath(relative_path)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError(f"generation member path escapes the generation root: {relative_path!r}")


def _validate_fixed_stage_name(stage_name: str) -> None:
    if (
        not isinstance(stage_name, str)
        or not stage_name
        or stage_name in {".", ".."}
        or "/" in stage_name
        or "\\" in stage_name
        or any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-" for char in stage_name)
    ):
        raise ValueError("fixed generation stage name is invalid")


def _rename_no_clobber(staged: Path, final: Path, *, directory_fd: int) -> None:
    """Use the native atomic exclusive rename or fail without moving either entry."""
    if sys.platform == "darwin":
        fn = _LIBC.renameatx_np
        flags = 0x4  # RENAME_EXCL
    elif sys.platform == "linux" and hasattr(_LIBC, "renameat2"):
        fn = _LIBC.renameat2
        flags = 0x1  # RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "atomic no-clobber rename unavailable")
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    rc = fn(directory_fd, os.fsencode(staged.name), directory_fd, os.fsencode(final.name), flags)
    if rc != 0:
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(final))
        raise OSError(err, os.strerror(err), str(final))


def publish_no_clobber(staged: Path, final: Path) -> None:
    """Atomically publish ``staged`` to ``final`` without overwriting.

    On macOS and Linux this uses the native atomic no-clobber
    rename: ``final`` either appears exactly once or the stage is left intact.
    On other platforms it falls back to hardlink+unlink.
    """
    staged = Path(staged)
    final = Path(final)
    if staged.parent != final.parent:
        raise ValueError("no-clobber publication requires sibling paths")
    parent_fd = _open_existing_directory_no_follow(staged.parent)
    try:
        if sys.platform in ("darwin", "linux"):
            _rename_no_clobber(staged, final, directory_fd=parent_fd)
        else:
            os.link(staged.name, final.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
            os.unlink(staged.name, dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)


def atomic_write_bytes(
    final: Path,
    data: bytes,
    *,
    mode: int = 0o600,
    stage_path: Path | None = None,
) -> None:
    """Write ``data`` to ``final`` atomically and without overwriting an existing file.

    Writes a private stage in the same directory, fsyncs it, publishes with
    ``publish_no_clobber``, then fsyncs the parent directory. Callers that have
    an externally frozen transaction name may supply ``stage_path``; it must be
    in the final file's parent and is still created with no-follow,
    no-clobber semantics.
    """
    parent = final.parent
    _ensure_directory_no_follow(parent)
    if not isinstance(data, bytes):
        raise TypeError("atomic_write_bytes data must be bytes")
    if stage_path is None:
        stage = parent / f".{final.name}.{secrets.token_hex(16)}.stage"
    else:
        stage = Path(stage_path)
        if stage.parent != parent or not stage.name or stage.name in {".", ".."}:
            raise ValueError("fixed atomic-write stage must be a sibling of the final path")
        stage_parent_fd = _open_existing_directory_no_follow(stage.parent)
        os.close(stage_parent_fd)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
    fd = _open_leaf_no_follow(stage, flags, mode)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            _unlink_no_follow(stage)
        except OSError:
            pass
        raise
    try:
        publish_no_clobber(stage, final)
    except BaseException:
        try:
            _unlink_no_follow(stage)
        except OSError:
            pass
        raise
    fsync_dir(parent)


def _validate_leaf_name(name: str) -> None:
    if not isinstance(name, str) or not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("filesystem leaf name is invalid")


def _open_directory_at(directory_fd: int, name: str) -> int:
    """Open one real child directory relative to a stable directory FD."""
    _validate_leaf_name(name)
    try:
        return os.open(name, _directory_open_flags(), dir_fd=directory_fd)
    except OSError as exc:
        raise ValueError(f"directory cannot be opened without following links: {name}") from exc


def _publish_no_clobber_at(directory_fd: int, staged_name: str, final_name: str) -> None:
    """Publish two sibling names through one already-open directory FD."""
    _validate_leaf_name(staged_name)
    _validate_leaf_name(final_name)
    if sys.platform in ("darwin", "linux"):
        _rename_no_clobber(Path(staged_name), Path(final_name), directory_fd=directory_fd)
    else:
        os.link(staged_name, final_name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd, follow_symlinks=False)
        os.unlink(staged_name, dir_fd=directory_fd)
    os.fsync(directory_fd)


def atomic_write_bytes_at(
    directory_fd: int,
    final_name: str,
    data: bytes,
    *,
    mode: int = 0o600,
    stage_name: str | None = None,
) -> None:
    """Atomically publish one new file relative to a stable directory FD."""
    _validate_leaf_name(final_name)
    if not isinstance(data, bytes):
        raise TypeError("atomic_write_bytes data must be bytes")
    if stage_name is None:
        stage_name = f".{final_name}.{secrets.token_hex(16)}.stage"
    else:
        _validate_fixed_stage_name(stage_name)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    flags |= getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(stage_name, flags, mode, dir_fd=directory_fd)
    except OSError:
        raise
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except BaseException:
        try:
            os.unlink(stage_name, dir_fd=directory_fd)
        except OSError:
            pass
        raise
    try:
        _publish_no_clobber_at(directory_fd, stage_name, final_name)
    except BaseException:
        try:
            os.unlink(stage_name, dir_fd=directory_fd)
        except OSError:
            pass
        raise


def atomic_write_json_at(directory_fd: int, final_name: str, payload: object, *, mode: int = 0o600) -> None:
    """Atomically publish compact-canonical JSON relative to a directory FD."""
    data = (compact_canonical_json(payload) + "\n").encode("utf-8")
    atomic_write_bytes_at(directory_fd, final_name, data, mode=mode)


def _open_relative_parent_fd(directory_fd: int, relative_path: str) -> tuple[int, str]:
    """Open the parent of a relative path through no-follow directory FDs."""
    _validate_member_path(relative_path)
    components = PurePosixPath(relative_path).parts
    parent_fd = os.dup(directory_fd)
    try:
        for component in components[:-1]:
            next_fd = os.open(component, _directory_open_flags(), dir_fd=parent_fd)
            os.close(parent_fd)
            parent_fd = next_fd
        return parent_fd, components[-1]
    except BaseException:
        os.close(parent_fd)
        raise


def _ensure_relative_directory_at(directory_fd: int, relative_path: str) -> int:
    """Create/open a relative directory tree below a stable directory FD."""
    if relative_path in {"", "."}:
        return os.dup(directory_fd)
    _validate_member_path(relative_path)
    current_fd = os.dup(directory_fd)
    try:
        for component in PurePosixPath(relative_path).parts:
            try:
                next_fd = os.open(component, _directory_open_flags(), dir_fd=current_fd)
            except FileNotFoundError:
                os.mkdir(component, 0o700, dir_fd=current_fd)
                next_fd = os.open(component, _directory_open_flags(), dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def read_regular_file_at_with_identity(
    directory_fd: int, relative_path: str, *, maximum_bytes: int = 16_777_216
) -> tuple[bytes, tuple[int, int, int]]:
    """Read one bounded regular file and return its opened device/inode/size."""
    if not isinstance(maximum_bytes, int) or isinstance(maximum_bytes, bool) or maximum_bytes < 0:
        raise ValueError("maximum_bytes is invalid")
    parent_fd, file_name = _open_relative_parent_fd(directory_fd, relative_path)
    file_fd: int | None = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | os.O_NOFOLLOW
        file_fd = os.open(file_name, flags, dir_fd=parent_fd)
        file_stat = os.fstat(file_fd)
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size > maximum_bytes:
            raise ValueError(f"file is not a bounded regular file: {relative_path}")
        remaining = file_stat.st_size
        chunks: list[bytes] = []
        while remaining:
            chunk = os.read(file_fd, min(1 << 20, remaining))
            if not chunk:
                raise ValueError(f"file ended before its recorded size: {relative_path}")
            chunks.append(chunk)
            remaining -= len(chunk)
        post_read_stat = os.fstat(file_fd)
        if _stat_snapshot(post_read_stat) != _stat_snapshot(file_stat):
            raise ValueError(f"file changed during bounded read: {relative_path}")
        return b"".join(chunks), (file_stat.st_dev, file_stat.st_ino, file_stat.st_size)
    except OSError as exc:
        raise ValueError(f"file cannot be opened without following links: {relative_path}") from exc
    finally:
        if file_fd is not None:
            os.close(file_fd)
        os.close(parent_fd)


def read_regular_file_at(directory_fd: int, relative_path: str, *, maximum_bytes: int = 16_777_216) -> bytes:
    """Read one bounded regular file relative to a stable directory FD."""
    data, _identity = read_regular_file_at_with_identity(
        directory_fd,
        relative_path,
        maximum_bytes=maximum_bytes,
    )
    return data


def _unlink_no_follow(path: Path) -> None:
    parent_fd = _open_existing_directory_no_follow(Path(path).parent)
    try:
        os.unlink(Path(path).name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def atomic_write_json(final: Path, payload: object, *, mode: int = 0o600) -> None:
    """Atomically write compact-canonical JSON + final LF to ``final``."""
    data = (compact_canonical_json(payload) + "\n").encode("utf-8")
    atomic_write_bytes(final, data, mode=mode)


def build_generation_directory(
    parent: Path,
    members: dict[str, bytes],
    *,
    stage_name: str | None = None,
    parent_fd: int | None = None,
) -> Path:
    """Create a private staging directory and write every member.

    ``members`` maps relative POSIX paths to exact bytes. The stage directory is
    named ``.task0258-<nonce>`` under ``parent`` unless ``stage_name`` supplies
    a fixed transaction name, and is created with mode 0o700. Every member is
    written with :func:`atomic_write_bytes` (mode 0o600). Returns the stage
    directory path; the caller is responsible for publishing it.
    """
    owns_parent_fd = parent_fd is None
    if owns_parent_fd:
        _ensure_directory_no_follow(parent)
        parent_fd = _open_existing_directory_no_follow(parent)
    else:
        parent_stat = os.fstat(parent_fd)
        if not stat.S_ISDIR(parent_stat.st_mode):
            raise ValueError("generation parent descriptor is not a directory")
    for relpath, data in members.items():
        _validate_member_path(relpath)
        if not isinstance(data, bytes):
            raise TypeError("generation member data must be bytes")
    if stage_name is not None:
        _validate_fixed_stage_name(stage_name)
    stage = parent / (stage_name or f".task0258-{secrets.token_hex(8)}")
    stage_fd: int | None = None
    stage_identity: tuple[int, int] | None = None
    try:
        assert parent_fd is not None
        os.mkdir(stage.name, 0o700, dir_fd=parent_fd)
        created_stat = os.stat(stage.name, dir_fd=parent_fd, follow_symlinks=False)
        if not stat.S_ISDIR(created_stat.st_mode):
            raise ValueError("generation stage is not a directory")
        stage_identity = (created_stat.st_dev, created_stat.st_ino)
        stage_fd = _open_directory_at(parent_fd, stage.name)
        _assert_directory_path_matches_fd(stage, stage_fd, label="generation stage")
        for relpath, data in members.items():
            relative = PurePosixPath(relpath)
            member_parent_fd = _ensure_relative_directory_at(stage_fd, str(relative.parent))
            try:
                atomic_write_bytes_at(member_parent_fd, relative.name, data, mode=0o600)
            finally:
                os.close(member_parent_fd)
            _assert_directory_path_matches_fd(stage, stage_fd, label="generation stage")
        _verify_generation_directory_fd(stage_fd, tuple(members))
    except BaseException:
        if stage_fd is not None:
            try:
                _remove_directory_tree_at(parent_fd, stage.name, expected_fd=stage_fd)
            except (OSError, ValueError) as cleanup_exc:
                raise ValueError("generation stage cleanup could not prove its identity") from cleanup_exc
        elif stage_identity is not None:
            try:
                _remove_directory_tree_at(parent_fd, stage.name, expected_identity=stage_identity)
            except (OSError, ValueError) as cleanup_exc:
                raise ValueError("generation stage cleanup could not prove its identity") from cleanup_exc
        raise
    finally:
        if stage_fd is not None:
            os.close(stage_fd)
        if owns_parent_fd:
            os.close(parent_fd)
    return stage


def _verify_absent_at(directory_fd: int, name: str) -> None:
    _validate_leaf_name(name)
    try:
        os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    raise FileExistsError(f"target already exists: {name}")


def _remove_directory_tree_at(
    directory_fd: int,
    name: str,
    *,
    expected_fd: int | None = None,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    """Remove an owned directory tree relative to a stable parent FD."""
    _validate_leaf_name(name)
    try:
        entry_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if expected_fd is not None:
        expected_stat = os.fstat(expected_fd)
        if (entry_stat.st_dev, entry_stat.st_ino) != (expected_stat.st_dev, expected_stat.st_ino):
            raise ValueError("directory cleanup target no longer matches its stable FD")
    if expected_identity is not None and (entry_stat.st_dev, entry_stat.st_ino) != expected_identity:
        raise ValueError("directory cleanup target no longer matches its creation identity")
    if not stat.S_ISDIR(entry_stat.st_mode):
        os.unlink(name, dir_fd=directory_fd)
        return
    root_fd = _open_directory_at(directory_fd, name)
    try:
        for child_name in os.listdir(root_fd):
            child_stat = os.stat(child_name, dir_fd=root_fd, follow_symlinks=False)
            if stat.S_ISDIR(child_stat.st_mode):
                _remove_directory_tree_at(root_fd, child_name)
            else:
                os.unlink(child_name, dir_fd=root_fd)
        current_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        opened_stat = os.fstat(root_fd)
        if (current_stat.st_dev, current_stat.st_ino) != (opened_stat.st_dev, opened_stat.st_ino):
            raise ValueError("directory cleanup target changed during removal")
    finally:
        os.close(root_fd)
    os.rmdir(name, dir_fd=directory_fd)


def _publish_generation_directory_locked(staged: Path, final: Path) -> None:
    verify_absent(final)
    if sys.platform not in ("darwin", "linux"):
        # A portable directory rename has no no-clobber primitive. Refuse
        # the trust-boundary operation instead of silently relying on the
        # cooperative flock against an unrelated publisher.
        raise OSError("atomic no-clobber directory publication is unavailable on this platform")
    publish_no_clobber(staged, final)


def _publish_generation_directory_locked_at(directory_fd: int, staged_name: str, final_name: str) -> None:
    """Publish a generation using one stable parent descriptor."""
    _verify_absent_at(directory_fd, final_name)
    if sys.platform not in ("darwin", "linux"):
        raise OSError("atomic no-clobber directory publication is unavailable on this platform")
    _publish_no_clobber_at(directory_fd, staged_name, final_name)


def publish_generation_directory(
    staged: Path,
    final: Path,
    *,
    flock_path: Path,
    under_lock_validator: Callable[[], None] | None = None,
) -> None:
    """Atomically publish a staged generation directory to ``final``.

    Under an exclusive flock on ``flock_path``, verifies ``final`` is absent then
    renames the stage (same-filesystem, atomic). The flock serializes concurrent
    publishers so the absence check is not TOCTOU-raced within this process
    family. Fsyncs the parent afterwards.
    """
    if not staged.is_dir() or staged.is_symlink():
        raise ValueError("staged generation must be a real directory")
    if not final.name or not is_safe_slug(final.name):
        raise ValueError("final generation name must be a safe slug")
    if staged.parent != final.parent:
        raise ValueError("staged and final generations must share one parent")
    _ensure_directory_no_follow(final.parent)
    _ensure_directory_no_follow(Path(flock_path).parent)
    _provision_lock_file(flock_path)
    parent_fd = _open_existing_directory_no_follow(final.parent)
    lock_parent_fd = _open_existing_directory_no_follow(Path(flock_path).parent)
    try:
        with exclusive_flock_at(lock_parent_fd, Path(flock_path).name, flock_path):
            if under_lock_validator is not None:
                under_lock_validator()
            _publish_generation_directory_locked_at(parent_fd, staged.name, final.name)
    finally:
        os.close(lock_parent_fd)
        os.close(parent_fd)


def _verify_generation_directory_fd(root_fd: int, expected_paths: tuple[str, ...]) -> None:
    """Verify exact no-symlink coverage from an already-open generation FD."""
    expected_files = {PurePosixPath(path) for path in expected_paths}
    expected_dirs = {PurePosixPath(".")}
    for path in expected_files:
        expected_dirs.update(PurePosixPath(*path.parts[:index]) for index in range(1, len(path.parts)))
    actual_files: set[PurePosixPath] = set()
    actual_dirs: set[PurePosixPath] = {PurePosixPath(".")}

    def walk(directory_fd: int, relative_parent: PurePosixPath) -> None:
        try:
            names = os.listdir(directory_fd)
        except OSError as exc:
            raise ValueError("published generation cannot be listed safely") from exc
        for name in names:
            relative = PurePosixPath(name) if relative_parent == PurePosixPath(".") else relative_parent / name
            try:
                entry_stat = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            except OSError as exc:
                raise ValueError(f"published generation member cannot be inspected: {relative}") from exc
            if stat.S_ISLNK(entry_stat.st_mode):
                raise ValueError(f"published generation contains a symlink: {relative}")
            if stat.S_ISDIR(entry_stat.st_mode):
                actual_dirs.add(relative)
                child_fd = os.open(name, _directory_open_flags(), dir_fd=directory_fd)
                try:
                    walk(child_fd, relative)
                finally:
                    os.close(child_fd)
            elif stat.S_ISREG(entry_stat.st_mode):
                actual_files.add(relative)
            else:
                raise ValueError(f"published generation contains a non-regular member: {relative}")

    walk(root_fd, PurePosixPath("."))
    if actual_files != expected_files or actual_dirs != expected_dirs:
        raise ValueError(
            f"published generation coverage drifted: expected_files={sorted(expected_files)!r} "
            f"actual_files={sorted(actual_files)!r} expected_dirs={sorted(expected_dirs)!r} "
            f"actual_dirs={sorted(actual_dirs)!r}"
        )


def verify_generation_directory_at(parent_fd: int, final_name: str, expected_paths: tuple[str, ...]) -> None:
    """Re-open a published generation relative to a stable parent FD."""
    try:
        root_fd = _open_directory_at(parent_fd, final_name)
    except ValueError as exc:
        raise ValueError("published generation is not a real directory") from exc
    try:
        _verify_generation_directory_fd(root_fd, expected_paths)
    finally:
        os.close(root_fd)


def verify_generation_directory(final: Path, expected_paths: tuple[str, ...]) -> None:
    """Re-open a published generation and verify exact no-symlink coverage."""
    final = Path(final)
    try:
        parent_fd = _open_existing_directory_no_follow(final.parent)
    except OSError as exc:
        raise ValueError("published generation parent is not a real directory") from exc
    try:
        verify_generation_directory_at(parent_fd, final.name, expected_paths)
    finally:
        os.close(parent_fd)


def seal_generation_directory(
    parent: Path,
    final_name: str,
    members: dict[str, bytes],
    expected_paths: tuple[str, ...],
    *,
    flock_path: Path,
    stage_name: str | None = None,
    pre_publish_validator: Callable[[], None] | None = None,
    pre_publish_validator_at: Callable[[int], None] | None = None,
    held_lock: FlockHandle | None = None,
    parent_fd: int | None = None,
    lock_parent_fd: int | None = None,
) -> Path:
    """Validate exact member coverage and atomically publish a generation.

    ``members``' relative-path set must equal ``expected_paths`` (no missing,
    extra, renamed, or duplicate member). Then builds and publishes the
    generation directory under ``parent`` as ``final_name``. When supplied,
    ``stage_name`` is rejected if it already exists and is checked for absence
    after publication. Returns the final path.
    """
    if not is_safe_slug(final_name):
        raise ValueError("generation final name must be a safe slug")
    if set(members) != set(expected_paths):
        raise ValueError(
            f"generation member coverage mismatch: "
            f"missing={sorted(set(expected_paths) - set(members))} "
            f"extra={sorted(set(members) - set(expected_paths))}"
        )
    for relpath in members:
        _validate_member_path(relpath)
    if held_lock is not None and not isinstance(held_lock, FlockHandle):
        raise TypeError("held_lock must be an active FlockHandle")
    parent = Path(parent)
    owns_parent_fd = parent_fd is None
    if owns_parent_fd:
        _ensure_directory_no_follow(parent)
        parent_fd = _open_existing_directory_no_follow(parent)
    else:
        parent_stat = os.fstat(parent_fd)
        if not stat.S_ISDIR(parent_stat.st_mode):
            raise ValueError("generation parent descriptor is not a directory")
    owns_lock_parent_fd = lock_parent_fd is None
    if owns_lock_parent_fd:
        _ensure_directory_no_follow(Path(flock_path).parent)
        _provision_lock_file(flock_path)
        lock_parent_fd = _open_existing_directory_no_follow(Path(flock_path).parent)
    else:
        lock_parent_stat = os.fstat(lock_parent_fd)
        if not stat.S_ISDIR(lock_parent_stat.st_mode):
            raise ValueError("generation lock parent descriptor is not a directory")
    final = parent / final_name
    staged: Path | None = None
    staged_fd: int | None = None
    staged_identity: tuple[int, int] | None = None
    try:
        if held_lock is None:
            held_lock = active_flock(flock_path)
        if held_lock is not None:
            held_lock.assert_held(flock_path, directory_fd=lock_parent_fd)
        lock_context = (
            nullcontext(held_lock)
            if held_lock is not None
            else exclusive_flock_at(lock_parent_fd, Path(flock_path).name, flock_path)
        )
        with lock_context as _active_lock:
            _assert_directory_path_matches_fd(parent, parent_fd, label="generation parent")
            if pre_publish_validator_at is not None:
                pre_publish_validator_at(parent_fd)
            if pre_publish_validator is not None:
                pre_publish_validator()
            staged = build_generation_directory(parent, members, stage_name=stage_name, parent_fd=parent_fd)
            try:
                staged_stat = os.stat(staged.name, dir_fd=parent_fd, follow_symlinks=False)
                if not stat.S_ISDIR(staged_stat.st_mode):
                    raise ValueError("generation stage is not a directory")
                staged_identity = (staged_stat.st_dev, staged_stat.st_ino)
                staged_fd = _open_directory_at(parent_fd, staged.name)
                _assert_directory_path_matches_fd(staged, staged_fd, label="generation stage")
                _verify_generation_directory_fd(staged_fd, expected_paths)
                _publish_generation_directory_locked_at(parent_fd, staged.name, final_name)
                _assert_directory_path_matches_fd(parent, parent_fd, label="generation parent")
                verify_generation_directory_at(parent_fd, final_name, expected_paths)
                final_fd = _open_directory_at(parent_fd, final_name)
                try:
                    _assert_directory_path_matches_fd(final, final_fd, label="published generation")
                finally:
                    os.close(final_fd)
                _verify_absent_at(parent_fd, staged.name)
            except BaseException:
                if staged is not None and staged_fd is not None:
                    try:
                        _remove_directory_tree_at(parent_fd, staged.name, expected_fd=staged_fd)
                    except (OSError, ValueError) as cleanup_exc:
                        raise ValueError("generation stage cleanup could not prove its identity") from cleanup_exc
                elif staged is not None and staged_identity is not None:
                    try:
                        _remove_directory_tree_at(parent_fd, staged.name, expected_identity=staged_identity)
                    except (OSError, ValueError) as cleanup_exc:
                        raise ValueError("generation stage cleanup could not prove its identity") from cleanup_exc
                raise
            finally:
                if staged_fd is not None:
                    os.close(staged_fd)
                    staged_fd = None
        return final
    finally:
        if owns_lock_parent_fd:
            os.close(lock_parent_fd)
        if owns_parent_fd:
            os.close(parent_fd)


__all__ = [
    "FlockHandle",
    "active_flock",
    "fsync_dir",
    "exclusive_flock",
    "exclusive_flock_at",
    "verify_absent",
    "read_regular_file_no_follow",
    "publish_no_clobber",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_bytes_at",
    "atomic_write_json_at",
    "build_generation_directory",
    "publish_generation_directory",
    "verify_generation_directory",
    "seal_generation_directory",
]
