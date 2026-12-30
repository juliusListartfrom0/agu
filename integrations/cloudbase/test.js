'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const { createHash } = require('node:crypto')
const { makeService } = require('./handler')
const { build } = require('./index')

function setup() {
  const db = {
    state: { players: { p: {}, q: {} }, matches: {}, player_match_stats: {} },
    async get(name, k) {
      return this.state[name]?.[k] ?? null
    },
    async put(name, k, v) {
      if (this.fail === name) throw new Error('injected')
      if (v === null) delete this.state[name][k]
      else (this.state[name] ??= {})[k] = structuredClone(v)
    },
    async find(name, where) {
      return Object.entries(this.state[name] || {})
        .filter(([, v]) => Object.entries(where).every(([k, x]) => v[k] === x))
        .map(([_id, v]) => ({ _id, ...v }))
    },
    async atomic(fn) {
      const temp = { ...this, state: structuredClone(this.state) }
      const r = await fn(temp)
      this.state = temp.state
      return r
    },
  }
  const handle = makeService(db, 'isolated')
  const call = (action, b = {}, publish = true) =>
    handle({ environment: 'isolated', action, ...b }, 'u', publish)
  const pkg = {
    matchId: 'm',
    matchDate: '2025-01-01',
    teamNames: ['a', 'b'],
    score: [2, 0],
    rows: ['p', 'q'].map((playerId, i) => ({
      playerId,
      side: i ? 'away' : 'home',
      points: i ? null : 2,
      rebounds: null,
      blocks: null,
      assists: null,
      steals: null,
      played: true,
    })),
    analysis: {
      game: 'g',
      revision: 3,
      windows: 1,
      submitted: 1,
      reviewed: 1,
      issues: [],
      independent_acceptance_passed: false,
      events: 2,
      sources: [{ sha: 'a'.repeat(64), frames: 10, excluded: false }],
      reviews: [
        {
          evidence: 'b'.repeat(64),
          origin: 'codex',
          source: 'a'.repeat(64),
          start: 0,
          stop: 10,
          disposition: 'events',
          reads: [{ first: 0, stop: 10, samples: 10 }],
        },
      ],
      facts: [
        {
          id: 'one',
          source: 'a'.repeat(64),
          frame: 2,
          kind: 'shot',
          value: 2,
          outcome: 'made',
          state: 'observed',
          team: 'home',
          actor: 'a',
        },
        {
          id: 'two',
          source: 'a'.repeat(64),
          frame: 8,
          kind: 'shot',
          value: 2,
          outcome: 'missed',
          state: 'observed',
          team: 'away',
          actor: 'b',
        },
      ],
      players: { p: { points: 2 }, q: {} },
      bindings: { 'home/a': 'p', 'away/b': 'q' },
      final_gap: [0, 0],
    },
  }
  async function save() {
    const raw = Buffer.from(JSON.stringify(pkg))
    const draft = createHash('sha256').update(raw).digest('hex')
    await call('chunk', { draft, index: 0, data: raw.toString('base64') })
    await call('seal', { draft, count: 1 })
    return { draft }
  }
  async function prepare() {
    const d = await save()
    const { expected } = await call('preview', d)
    return { ...d, expected, requestId: 'r1', complete: true }
  }
  return { db, pkg, call, save, prepare }
}

test('private drafts, publication, retry, receipt and reversible creation', async () => {
  const { db, call, prepare } = setup()
  const b = await prepare()
  assert.deepEqual(db.state.matches, {})
  await assert.rejects(call('publish', b, false), /denied/)
  await assert.rejects(call('publish', { ...b, complete: false }), /confirmation/)
  const receipt = await call('publish', b)
  assert.deepEqual(await call('publish', b), receipt)
  assert.equal(db.state.matches.m.playerStats[0].points, 2)
  assert.equal(Object.values(db.state.player_match_stats).length, 2)
  assert.equal((await call('receipt', b)).current, true)
  await assert.rejects(call('publish', { ...b, expected: 'different' }), /conflict/)
  const undo = { requestId: 'undo', published: 'r1' }
  const r = await call('rollback', undo)
  assert.deepEqual(await call('rollback', undo), r)
  assert.deepEqual(db.state.matches, {})
  assert.deepEqual(db.state.player_match_stats, {})
  assert.equal((await call('receipt', b)).current, false)
})
test('partial data and mismatched environment fail closed', async () => {
  const { pkg, call, save } = setup()
  pkg.analysis.issues = [['missing', 'no_actor']]
  await assert.rejects(call('preview', await save()), /incomplete/)
  await assert.rejects(call('find', { environment: 'elsewhere' }), /environment/)
})
test('version drift, uid scopes, transaction failure and intervening updates', async () => {
  const { db, call, prepare } = setup()
  db.state.matches.m = {
    matchDate: '2025-01-01',
    status: 'finalized',
    matchStatus: 'finished',
    teamNames: ['a', 'b'],
    mvpPlayerId: 'p',
    playerStats: [{ playerId: 'p', rating: 8 }],
  }
  db.state.player_match_stats.old = { matchId: 'm', playerId: 'p', points: 1 }
  const old = await prepare()
  db.state.matches.m.other = 'preserved'
  await assert.rejects(call('publish', old), /stale/)
  const b = await prepare()
  db.fail = 'matches'
  await assert.rejects(call('publish', b), /injected/)
  assert.equal(db.state.player_match_stats.old.points, 1)
  db.fail = null
  await call('publish', b)
  assert.equal(db.state.player_match_stats.old.points, 2)
  assert.equal(db.state.matches.m.mvpPlayerId, 'p')
  assert.equal(db.state.matches.m.playerStats[0].rating, 8)
  db.state.matches.m.other = 'changed'
  await assert.rejects(call('rollback', { published: 'r1', requestId: 'undo' }), /stale/)
})
test('disabled operators and stale index conflict', async () => {
  const { db, prepare } = setup()
  const endpoint = build({
    db,
    env: 'isolated',
    readers: new Set(),
    publishers: new Set(),
    verify: async () => null,
  })
  assert.equal(
    (await endpoint({ httpMethod: 'POST', headers: { authorization: 'Bearer fixture' } })).statusCode,
    403
  )
  db.state.player_match_stats.old = { matchId: 'm', playerId: 'p', played: false }
  await assert.rejects(prepare(), /index conflict/)
})
test('reject summaries inconsistent with source events and unviewed ranges', async () => {
  const { pkg, call, save } = setup()
  pkg.analysis.facts[0].value = 3
  await assert.rejects(call('preview', await save()), /totals mismatch/)
  pkg.analysis.reviews[0].reads[0].first = 2
  await assert.rejects(call('preview', await save()), /coverage gap/)
})

test('roster returns only candidate IDs and nicknames for the requested game', async () => {
  const { db, call } = setup()
  db.state.players.p = { nickname: 'A', privateField: 'private' }
  db.state.players.r = { nickname: 'B' }
  db.state.matches.m = {
    grouping: { teams: [{ playerIds: ['p', 'q'] }] },
    playerStats: [{ playerId: 'p' }, { playerId: 'q', played: false }],
  }
  assert.deepEqual(await call('roster', { matchId: 'm' }, false), {
    matchId: 'm',
    players: [{ playerId: 'p', nickname: 'A' }],
  })
  await assert.rejects(call('roster', { matchId: 'missing' }, false), /unknown match/)
})

test('a draft cannot omit a window or count events in excluded or empty footage', async () => {
  const { call, pkg, save } = setup()
  const s = pkg.analysis.sources[0]
  s.frames = 11
  await assert.rejects(call('preview', await save()), /missing source frames/)
  s.frames = 10
  s.excluded = true
  await assert.rejects(call('preview', await save()), /unknown evidence/)
  s.excluded = false
  pkg.analysis.reviews[0].disposition = 'empty'
  await assert.rejects(call('preview', await save()), /missing window/)
})

test('preview rejects sparse samples, pending drafts, rechecks and cancelled makes', async () => {
  const { pkg, call, save } = setup()
  const a = pkg.analysis
  a.reviews[0].reads[0].samples = 8
  await assert.rejects(call('preview', await save()), /coverage gap/)
  a.reviews[0].reads = [
    { first: 0, stop: 3, samples: 3 },
    { first: 3, stop: 10, samples: 7 },
  ]
  await call('preview', await save())
  for (const flag of ['open_drafts', 'rechecking']) {
    a[flag] = 1
    await assert.rejects(call('preview', await save()), /incomplete evidence/)
    delete a[flag]
  }
  a.facts[0].ruling = 'cancelled'
  await assert.rejects(call('preview', await save()), /invalid cancelled attempt/)
})
