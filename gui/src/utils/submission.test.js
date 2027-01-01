import { afterEach, expect, it, vi } from 'vitest';
import { submitSpecialist, savedSubmission, recoverSubmission, forgetSubmission } from './submission';

afterEach(() => vi.unstubAllGlobals());

it('retains only an API-scoped ID before POST and fences stale cleanup', async () => {
  const storage = new Map();
  vi.stubGlobal('sessionStorage', {
    getItem: k => storage.get(k), setItem: (k,v) => storage.set(k,v), removeItem: k => storage.delete(k),
  });
  const request = vi.fn(async (url, options) => {
    expect(savedSubmission('/local')).toBe(options.body.get('submission_id'));
    return Response.json({ job_id: 'a'.repeat(32) });
  });
  vi.stubGlobal('fetch', request);
  const submit = () => submitSpecialist('/local', { Authorization: 'private' }, new FormData(), new AbortController());
  await submit();
  const old = savedSubmission('/local');
  expect([...storage.values()]).toEqual([old]);
  expect(savedSubmission('/other')).toBeNull();
  await submit();
  forgetSubmission('/local', old);
  expect(savedSubmission('/local')).toMatch(/^[a-f0-9]{32}$/);
  request.mockResolvedValueOnce(Response.json({}, { status: 422 }));
  await expect(submit()).rejects.toThrow('422');
  expect(storage.size).toBe(0);
});

it('never restores a mismatched snapshot or follows an invalid job ID', async () => {
  const id = 'b'.repeat(32);
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ job_id: '../wrong' }))
    .mockResolvedValueOnce(Response.json({ job_id: id }))
    .mockResolvedValueOnce(Response.json({ job_id: 'c'.repeat(32), status: 'COMPLETED' }));
  vi.stubGlobal('fetch', request);
  const resume = () => recoverSubmission('', {}, id, new AbortController().signal);
  await expect(resume()).rejects.toThrow('Invalid job ID');
  await expect(resume()).rejects.toThrow('Cannot confirm');
  expect(request).toHaveBeenCalledTimes(3);
  expect(request.mock.calls.every(([, options]) => !options.method && !options.body)).toBe(true);
});

it('stops reconnecting on a receipt hold', async () => {
  const id = 'a'.repeat(32);
  const request = vi.fn().mockResolvedValue(Response.json({}, { status: 409 }));
  vi.stubGlobal('fetch', request);
  await expect(recoverSubmission('', {}, id, new AbortController().signal)).rejects.toThrow('receipt repair');
  expect(request).toHaveBeenCalledTimes(1);
});

it('recovers a lost acceptance by id without resending the body', async () => {
  const request = vi.fn().mockRejectedValueOnce(new TypeError('lost')).mockResolvedValueOnce(Response.json({ job_id: 'd'.repeat(32) }));
  vi.stubGlobal('fetch', request);
  const form = new FormData();
  const controller = new AbortController();
  const job = await submitSpecialist('', {}, form, controller);
  expect(job.job_id).toBe('d'.repeat(32));
  expect(form.get('submission_id')).toMatch(/^[a-f0-9]{32}$/);
  expect(request).toHaveBeenCalledTimes(2);
  expect(request).toHaveBeenLastCalledWith('/api/submissions/' + form.get('submission_id'), { headers: {}, signal: controller.signal });
});

it('surfaces field validation without retrying', async () => {
  const request = vi.fn().mockResolvedValue(Response.json({ detail: [{ loc: ['body','qa_mode'], msg: 'invalid choice' }] }, { status: 422 }));
  vi.stubGlobal('fetch', request);
  await expect(submitSpecialist('', {}, new FormData(), new AbortController())).rejects.toThrow('qa_mode — invalid choice');
  expect(request).toHaveBeenCalledTimes(1);
});

it('drops stale acceptance after reset even if fetch ignores abort', async () => {
  const controller = new AbortController();
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(Response.json({ job_id: 'old' })));
  const attempt = submitSpecialist('', {}, new FormData(), controller);
  controller.abort();
  await expect(attempt).rejects.toMatchObject({ name: 'AbortError' });
});
