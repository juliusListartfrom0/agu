'use strict'
const { makeService } = require('./handler')

function adapter(db) {
  return {
    async get(name, id) {
      const { data } = await db.collection(name).doc(id).get()
      const doc = Array.isArray(data) ? data[0] : data
      if (!doc) return null
      const { _id, ...fields } = doc
      return fields
    },
    async put(name, id, row) {
      const doc = db.collection(name).doc(id)
      if (row === null) await doc.remove()
      else await doc.set(row)
    },
    async find(name, where) {
      const rows = []
      for (let i = 0; i < 10; i++) {
        const { data } = await db
          .collection(name)
          .where(where)
          .orderBy('_id', 'asc')
          .skip(i * 50)
          .limit(50)
          .get()
        rows.push(...data)
        if (data.length < 50) return rows
      }
      throw new Error('too many candidates')
    },
    atomic: (fn) => db.runTransaction((tx) => fn(adapter(tx))),
  }
}

function build({ env, readers, publishers, verify, db }) {
  const handle = makeService(db, env)
  return async (event) => {
    const reply = (statusCode, body) => ({
      statusCode,
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    })
    try {
      const authorization = event.headers?.authorization || event.headers?.Authorization
      if (!env || event.httpMethod !== 'POST' || !/^Bearer \S+$/.test(authorization || ''))
        return reply(403, { ok: false })
      const uid = await verify(authorization)
      if (!uid || !(readers.has(uid) || publishers.has(uid))) return reply(403, { ok: false })
      const data = JSON.parse(event.body)
      const result = await handle(data, uid, publishers.has(uid))
      return reply(200, { ok: true, environment: env, result })
    } catch {
      return reply(409, { ok: false, error: 'Check target, coverage, version and request receipt.' })
    }
  }
}

exports.build = build
exports.adapter = adapter
exports.main = async (event) => {
  const env = process.env.BASKETBALL_ENV
  if (!env || !/^[a-z0-9-]+$/.test(env)) throw new Error('missing environment')
  const ids = (k) =>
    new Set(
      (process.env[k] || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
    )
  const db = require('@cloudbase/node-sdk').init({ env }).database()
  return build({
    env,
    db: adapter(db),
    readers: ids('AGU_REVIEWER_IDS'),
    publishers: ids('AGU_PUBLISHER_IDS'),
    async verify(authorization) {
      const r = await fetch(`https://${env}.api.tcloudbasegateway.com/auth/v1/user/me`, {
        headers: { Authorization: authorization },
        redirect: 'error',
        signal: AbortSignal.timeout(4500),
      })
      if (!r.ok) return null
      const body = await r.json()
      const u = body.data || body
      return u.sub || u.uid || u.id || null
    },
  })(event)
}
