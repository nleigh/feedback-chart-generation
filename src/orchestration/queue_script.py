from __future__ import annotations

TRANSITION = """
local expected = {'list', 'hash', 'zset'}
for i = 1, 3 do
    local kind = redis.call('TYPE', KEYS[i]).ok
    if kind ~= 'none' and kind ~= expected[i] then
        return redis.error_reply('Invalid queue schema')
    end
end
for i = 4, #KEYS do
    if redis.call('EXISTS', KEYS[i]) ~= 0 then
        return redis.error_reply('Legacy queue requires explicit migration')
    end
end
local args = cjson.decode(ARGV[2])
local stamp = redis.call('TIME')
local now = tonumber(stamp[1]) + tonumber(stamp[2]) / 1000000
local op = ARGV[1]
local function read(id)
    local value = redis.call('HGET', KEYS[2], id)
    if value then return cjson.decode(value) end
    return nil
end
local function save(id, record)
    redis.call('HSET', KEYS[2], id, cjson.encode(record))
end
local function owns(record)
    return record and record.state == 'leased' and
        record.lease.lease_id == args.lease_id and
        record.lease.worker_id == args.worker_id and
        record.lease.expires_at > now
end
local function retry(id, record, budget, message)
    record.retry_count = record.retry_count + 1
    record.lease = nil
    record.updated_at = now
    local action = 'requeued'
    if record.retry_count > budget then
        record.state = 'dead_lettered'
        record.error = message
        action = 'dead_lettered'
    else
        record.state = 'pending'
    end
    save(id, record)
    redis.call('ZREM', KEYS[3], id)
    if action == 'requeued' then redis.call('RPUSH', KEYS[1], id) end
    return {task_id=id, action=action, retry_count=record.retry_count,
        task_json=record.task_json, error=message}
end
if op == 'submit' then
    local prior = read(args.task_id)
    if prior then
        if prior.digest == args.digest then return cjson.encode('duplicate') end
        return cjson.encode('conflict')
    end
    if redis.call('HLEN', KEYS[2]) >= args.max_records then
        return cjson.encode('capacity')
    end
    save(args.task_id, {digest=args.digest, task_json=args.task_json,
        retry_count=0, state='pending', updated_at=now})
    redis.call('RPUSH', KEYS[1], args.task_id)
    return cjson.encode('submitted')
elseif op == 'claim' then
    local id = redis.call('LINDEX', KEYS[1], 0)
    if not id then return cjson.encode(false) end
    local record = read(id)
    if not record or record.state ~= 'pending' then
        return redis.error_reply('Pending record is inconsistent')
    end
    record.state = 'leased'
    record.lease = {task_id=id, worker_id=args.worker_id, lease_id=args.lease_id,
        acquired_at=now, expires_at=now+args.duration, retry_count=record.retry_count}
    record.updated_at = now
    save(id, record)
    redis.call('LPOP', KEYS[1])
    redis.call('ZADD', KEYS[3], record.lease.expires_at, id)
    return cjson.encode(record)
elseif op == 'return_unstarted' then
    local record = read(args.task_id)
    if not owns(record) then return cjson.encode(false) end
    record.state = 'pending'
    record.lease = nil
    record.updated_at = now
    save(args.task_id, record)
    redis.call('ZREM', KEYS[3], args.task_id)
    redis.call('LPUSH', KEYS[1], args.task_id)
    return cjson.encode(true)
elseif op == 'renew' then
    local record = read(args.task_id)
    if not owns(record) then return cjson.encode(false) end
    record.lease.expires_at = now + args.duration
    record.updated_at = now
    save(args.task_id, record)
    redis.call('ZADD', KEYS[3], record.lease.expires_at, args.task_id)
    return cjson.encode(record.lease)
elseif op == 'complete' then
    local record = read(args.task_id)
    if not owns(record) then return cjson.encode(false) end
    record.state = 'completed'
    record.completed_lease_id = record.lease.lease_id
    record.lease = nil
    record.task_json = nil
    record.publication = args.publication
    record.updated_at = now
    save(args.task_id, record)
    redis.call('ZREM', KEYS[3], args.task_id)
    return cjson.encode(true)
elseif op == 'fail' then
    local record = read(args.task_id)
    if not owns(record) then return cjson.encode(false) end
    return cjson.encode(retry(args.task_id, record, args.budget, args.error))
elseif op == 'reap' then
    local ids = redis.call('ZRANGEBYSCORE', KEYS[3], '-inf', now, 'LIMIT', 0, args.limit)
    local records = {}
    for i, id in ipairs(ids) do
        local record = read(id)
        if not record or record.state ~= 'leased' then
            return redis.error_reply('Inflight record is inconsistent')
        end
        records[i] = record
    end
    local outcomes = {}
    for i, id in ipairs(ids) do
        if records[i].lease.expires_at <= now then
            table.insert(outcomes, retry(id, records[i], args.budget, 'Lease expired'))
        end
    end
    return cjson.encode(outcomes)
elseif op == 'read' then
    return cjson.encode(read(args.task_id) or false)
elseif op == 'size' then
    return cjson.encode(redis.call('LLEN', KEYS[1]))
elseif op == 'clear' then
    redis.call('DEL', KEYS[1], KEYS[2], KEYS[3])
    return cjson.encode(true)
end
return redis.error_reply('Unknown queue operation')
"""
