'use strict'
const { createHash } = require('node:crypto')
const stats = ['points', 'rebounds', 'assists', 'steals', 'blocks']
const revisions = 'agu_stat_revisions'
const drafts = 'agu_analysis_jobs'
const index = 'player_match_stats'
const hash = (v) => createHash('sha256').update(v).digest('hex')
const canonical = (v) =>
  JSON.stringify(v, (_, x) =>
    x && typeof x === 'object' && !Array.isArray(x)
      ? Object.fromEntries(
          Object.keys(x)
            .sort()
            .map((k) => [k, x[k]])
        )
      : x
  )
const digest = (v) => hash(canonical(v))
const ensure = (ok, message = 'invalid request') => {
  if (!ok) throw new Error(message)
}
const id = (x) => typeof x === 'string' && /^[a-zA-Z0-9_-]{1,96}$/.test(x)
const count = (n) => Number.isSafeInteger(n) && n >= 0 && n <= 999
const date = (x) =>
  typeof x === 'string' && /^\d{4}-\d\d-\d\d$/.test(x) && new Date(x).toISOString().slice(0, 10) === x
const chunkKey = (d, i) => hash(d + '-' + i)
const validHash = (s) => typeof s === 'string' && /^[0-9a-f]{64}$/.test(s)

async function load(db, d, n) {
  ensure(validHash(d) && Number.isInteger(n) && n > 0 && n <= 128)
  const parts = []
  for (let i = 0; i < n; i++) {
    const part = await db.get('agu_game_events', chunkKey(d, i))
    ensure(part && part.draft === d && part.index === i, 'missing chunk')
    parts.push(Buffer.from(part.data, 'base64'))
  }
  const raw = Buffer.concat(parts)
  ensure(hash(raw) === d, 'digest mismatch')
  const p = JSON.parse(raw.toString('utf8'))
  ensure(id(p.matchId) && date(p.matchDate) && id(p.analysis.game) && Number.isSafeInteger(p.analysis.revision))
  return p
}

function validate(p) {
  const a = p.analysis
  ensure(
    a.independent_acceptance_passed === false &&
      a.windows > 0 &&
      a.windows === a.reviewed &&
      (a.open_drafts ?? 0) === 0 &&
      (a.rechecking ?? 0) === 0 &&
      a.submitted === a.windows &&
      a.issues.length === 0 &&
      a.final_gap.length === 2 &&
      a.final_gap.every((x) => x === 0),
    'incomplete evidence'
  )
  ensure(
    p.teamNames.length === 2 &&
      p.teamNames[0] !== p.teamNames[1] &&
      p.teamNames.every((x) => typeof x === 'string' && x.trim() === x && x.length > 0 && x.length <= 40)
  )
  ensure(Array.isArray(p.score) && p.score.length === 2 && p.score.every(count))
  ensure(
    p.rows.length > 0 && p.rows.length <= 40 && new Set(p.rows.map((r) => r.playerId)).size === p.rows.length
  )
  ensure(a.events === a.facts.length && Object.keys(a.players).length === p.rows.length)
  ensure(
    a.reviews.length === a.windows &&
      a.reviews.every(
        (r) =>
          ['codex', 'human'].includes(r.origin) &&
          ['events', 'empty'].includes(r.disposition) &&
          r.reads.length &&
          r.stop > r.start &&
          r.reads.reduce((at, span) => {
            ensure(
              span.first === at &&
                Number.isSafeInteger(span.stop) &&
                span.stop > at &&
                span.samples === span.stop - at,
              'coverage gap'
            )
            return span.stop
          }, r.start) === r.stop
      ),
    'unreviewed source'
  )
  const sources = new Map(a.sources.map((s) => [s.sha, s]))
  ensure(
    sources.size === a.sources.length &&
      a.reviews.every((r) => validHash(r.evidence) && sources.get(r.source)?.excluded === false),
    'unknown evidence'
  )
  for (const s of sources.values()) {
    ensure(validHash(s.sha) && Number.isSafeInteger(s.frames) && s.frames > 0, 'invalid source')
    if (s.excluded) continue
    const end = a.reviews
      .filter((r) => r.source === s.sha)
      .sort((x, y) => x.start - y.start)
      .reduce((at, r) => {
        ensure(r.start === at && Number.isSafeInteger(r.stop), 'window gap or overlap')
        return r.stop
      }, 0)
    ensure(end === s.frames, 'missing source frames')
  }
  const derived = new Map()
  const ids = new Set()
  for (const f of a.facts) {
    ensure(id(f.id) && !ids.has(f.id), 'duplicate event')
    ids.add(f.id)
    if (f.state === 'void') continue
    ensure(f.state === 'observed', 'pending event')
    if (['scoreboard', 'lineup', 'note'].includes(f.kind)) continue
    ensure(
      a.reviews.some(
        (w) => w.disposition === 'events' && w.source === f.source && w.start <= f.frame && f.frame < w.stop
      ),
      'missing window'
    )
    const player = a.bindings[f.team + '/' + f.actor]
    ensure(id(player) && p.rows.some((r) => r.playerId === player && r.side === f.team), 'unlinked actor')
    const c = derived.get(player) || {}
    if (['shot', 'free_throw'].includes(f.kind)) {
      ensure(
        ['made', 'missed'].includes(f.outcome) && (f.kind === 'shot' ? [2, 3] : [1]).includes(f.value),
        'partial shot'
      )
      if (f.ruling === 'cancelled') {
        ensure(f.kind === 'free_throw' && f.outcome === 'missed', 'invalid cancelled attempt')
      }
      if (f.outcome === 'made') c.points = (c.points || 0) + f.value
    } else {
      ensure(['assist', 'rebound', 'steal', 'block', 'turnover', 'foul'].includes(f.kind), 'unexpected event')
      const field = f.kind + 's'
      c[field] = (c[field] || 0) + 1
    }
    derived.set(player, c)
  }
  const totals = { home: 0, away: 0 }
  for (const r of p.rows) {
    ensure(id(r.playerId) && ['home', 'away'].includes(r.side) && r.played === true)
    ensure(Object.entries(a.bindings).some(([key, val]) => val === r.playerId && key.startsWith(r.side + '/')))
    ensure(derived.has(r.playerId), 'player missing from source')
    for (const k of stats) {
      ensure((derived.get(r.playerId)[k] ?? null) === r[k], 'event totals mismatch')
      ensure(
        (r[k] === null || count(r[k])) && (a.players[r.playerId][k] ?? null) === r[k],
        'invalid player projection'
      )
    }
    totals[r.side] += r.points ?? 0
  }
  ensure(totals.home === p.score[0] && totals.away === p.score[1], 'score mismatch')
}

async function snapshot(db, matchId, keys) {
  const match = await db.get('matches', matchId)
  const rows = {}
  for (const k of keys) rows[k] = await db.get(index, k)
  return { match, rows }
}

function project(p, before, keys, draft) {
  validate(p)
  const old = before.match
  if (old) {
    ensure(
      old.status === 'finalized' &&
        old.matchStatus === 'finished' &&
        old.matchDate === p.matchDate &&
        canonical(old.teamNames) === canonical(p.teamNames),
      'match conflict'
    )
    ensure(
      !old.quarters?.length || (old.scoreUs === p.score[0] && old.scoreOpponent === p.score[1]),
      'quarter conflict'
    )
  }
  const prior = old?.playerStats ?? []
  const ids = p.rows.map((r) => r.playerId)
  const active = prior.filter((r) => r.played !== false)
  ensure(
    active.every((r) => ids.includes(r.playerId)) &&
      new Set(active.map((r) => r.playerId)).size === active.length,
    'unresolved existing rows'
  )
  ensure(
    prior.every((r) => r.played !== false || !ids.includes(r.playerId)),
    'excluded player'
  )
  const bySide = (side) => p.rows.filter((r) => r.side === side).map((r) => r.playerId)
  const grouping = old?.grouping ?? { teamAPlayerIds: bySide('home'), teamBPlayerIds: bySide('away') }
  const rows = {}
  const playerStats = p.rows.map((r, i) => {
    if (grouping.teams?.length) {
      const assigned = grouping.teams.filter((t) => t.playerIds?.includes(r.playerId))
      ensure(
        assigned.length === 1 && assigned[0].teamName === p.teamNames[r.side === 'home' ? 0 : 1],
        'team conflict'
      )
    } else {
      const [home, away] = [grouping.teamAPlayerIds, grouping.teamBPlayerIds].map(
        (a) => !!a?.includes(r.playerId)
      )
      ensure(home !== away && home === (r.side === 'home'), 'team conflict')
    }
    const row = before.rows[keys[i]]
    ensure(
      !row || (row.matchId === p.matchId && row.playerId === r.playerId && row.played !== false),
      'index conflict'
    )
    const embedded = active.find((v) => v.playerId === r.playerId)
    const patch = { playerId: r.playerId, played: true }
    for (const k of stats) {
      ensure(r[k] !== null || (row?.[k] == null && embedded?.[k] == null), 'refuse erasing observed stat')
      patch[k] = r[k]
    }
    rows[keys[i]] = { ...row, ...patch, matchId: p.matchId, matchDate: p.matchDate }
    return { ...embedded, ...patch }
  })
  const [scoreUs, scoreOpponent] = p.score
  const match = {
    ...old,
    matchDate: p.matchDate,
    teamNames: p.teamNames,
    grouping,
    scoreUs,
    scoreOpponent,
    result: scoreUs === scoreOpponent ? 'draw' : scoreUs > scoreOpponent ? 'win' : 'loss',
    status: 'finalized',
    matchStatus: 'finished',
    playerStats: [...playerStats, ...prior.filter((r) => r.played === false)],
    aguRevision: draft,
  }
  return { match, rows }
}

async function apply(tx, matchId, after) {
  for (const [k, row] of Object.entries(after.rows)) await tx.put(index, k, row)
  await tx.put('matches', matchId, after.match)
}

function makeService(db, env) {
  return async (b, uid, canPublish = false) => {
    ensure(b.environment === env && env && uid, 'wrong environment')
    const { action, draft, requestId } = b
    if (action === 'find') {
      ensure(date(b.matchDate))
      const list = await db.find('matches', { matchDate: b.matchDate })
      return {
        matches: list.map(({ _id, teamNames, scoreUs, scoreOpponent }) => ({
          id: _id,
          teamNames,
          scoreUs,
          scoreOpponent,
        })),
      }
    }
    if (action === 'roster') {
      ensure(id(b.matchId))
      const match = await db.get('matches', b.matchId)
      ensure(match, 'unknown match')
      const grouping = match.grouping || {}
      const excluded = new Set(
        (match.playerStats || []).filter((r) => r.played === false).map((r) => r.playerId)
      )
      const candidates = new Set([
        ...(grouping.teamAPlayerIds || []),
        ...(grouping.teamBPlayerIds || []),
        ...(grouping.teams || []).flatMap((t) => t.playerIds || []),
        ...(match.playerStats || []).map((r) => r.playerId),
      ])
      ensure(candidates.size <= 80, 'roster too large')
      const players = []
      for (const playerId of candidates) {
        ensure(id(playerId))
        if (excluded.has(playerId)) continue
        const player = await db.get('players', playerId)
        players.push({ playerId, nickname: typeof player?.nickname === 'string' ? player.nickname : null })
      }
      return { matchId: b.matchId, players }
    }
    if (action === 'chunk') {
      ensure(
        validHash(draft) &&
          Number.isInteger(b.index) &&
          b.index >= 0 &&
          b.index < 128 &&
          typeof b.data === 'string' &&
          b.data.length <= 64000
      )
      const k = chunkKey(draft, b.index)
      return db.atomic(async (tx) => {
        const prior = await tx.get('agu_game_events', k)
        ensure(!prior || prior.data === b.data, 'immutable chunk')
        if (!prior) await tx.put('agu_game_events', k, { draft, index: b.index, data: b.data })
        return { index: b.index }
      })
    }
    if (action === 'seal') {
      const p = await load(db, draft, b.count)
      await db.put(drafts, draft, {
        count: b.count,
        game: p.analysis.game,
        revision: p.analysis.revision,
        matchId: p.matchId,
        uid,
      })
      return { draft, revision: p.analysis.revision }
    }
    if (action === 'receipt') {
      ensure(id(requestId))
      const rec = await db.get(revisions, requestId)
      if (!rec) return { found: false }
      const current = await snapshot(db, rec.matchId, Object.keys(rec.before.rows))
      return { found: true, ...rec.receipt, current: digest(current) === rec.afterHash }
    }
    ensure(['preview', 'publish', 'rollback'].includes(action))
    const write = action !== 'preview'
    if (write) ensure(canPublish && id(requestId), 'publication denied')
    const signature = digest({ b, uid })
    const prior = async (tx) => {
      const rec = await tx.get(revisions, requestId)
      ensure(!rec || rec.signature === signature, 'request ID conflict')
      return rec?.receipt
    }
    if (write) {
      const done = await prior(db)
      if (done) return done
    }
    let p, keys, matchId, rollback
    if (action === 'rollback') {
      ensure(id(b.published))
      rollback = await db.get(revisions, b.published)
      ensure(rollback?.receipt.action === 'publish', 'unknown publication')
      matchId = rollback.matchId
      keys = Object.keys(rollback.before.rows)
    } else {
      ensure(validHash(draft))
      const meta = await db.get(drafts, draft)
      ensure(meta, 'draft not sealed')
      p = await load(db, draft, meta.count)
      validate(p)
      matchId = p.matchId
      const indexes = await db.find(index, { matchId })
      const map = new Map(indexes.map((r) => [r.playerId, r._id]))
      ensure(
        map.size === indexes.length &&
          indexes.every((r) => r.played === false || p.rows.some((x) => x.playerId === r.playerId)),
        'ambiguous index'
      )
      keys = p.rows.map((r) => map.get(r.playerId) ?? hash(matchId + '/' + r.playerId).slice(0, 32))
      for (const r of p.rows) ensure(await db.get('players', r.playerId), 'unknown player')
      if (write) ensure(b.complete === true, 'confirmation required')
    }
    return db.atomic(async (tx) => {
      if (write) {
        const done = await prior(tx)
        if (done) return done
      }
      const before = await snapshot(tx, matchId, keys)
      const expected = digest({ before, draft })
      const after = rollback ? rollback.before : project(p, before, keys, draft)
      if (!write) {
        const view = (m) =>
          m && {
            teamNames: m.teamNames,
            score: [m.scoreUs, m.scoreOpponent],
            rows: m.playerStats?.map((r) =>
              Object.fromEntries(['playerId', 'played', ...stats].map((k) => [k, r[k]]))
            ),
          }
        return { matchId, expected, before: view(before.match), after: view(after.match) }
      }
      ensure(rollback ? digest(before) === rollback.afterHash : b.expected === expected, 'stale revision')
      if (!rollback) ensure(before.match?.aguRevision !== draft, 'already published')
      const receipt = { requestId, action, matchId, revision: digest(after) }
      await apply(tx, matchId, after)
      await tx.put(revisions, requestId, {
        signature,
        before,
        matchId,
        afterHash: receipt.revision,
        receipt,
        uid,
      })
      return receipt
    })
  }
}
module.exports = { makeService }
