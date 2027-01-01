const key = base => `studio:submission:${base}`;
const validId = id => typeof id === 'string' && /^[a-f0-9]{32}$/.test(id);

export function savedSubmission(base) {
  try {
    const id = sessionStorage.getItem(key(base));
    return validId(id) ? id : null;
  } catch {
    return null;
  }
}

export function forgetSubmission(base, id) {
  try {
    if (id && savedSubmission(base) === id) sessionStorage.removeItem(key(base));
  } catch {
    // Storage can be disabled by the browser.
  }
}

export async function recoverSubmission(base, headers, id, signal) {
  if (!validId(id)) throw new Error('Invalid submission ID');
  const { job_id: jobId } = await findSubmission(base, headers, id, signal);
  signal.throwIfAborted();
  const response = await fetch(`${base}/api/jobs/${jobId}`, { headers, signal });
  if (!response.ok) throw new Error(`Could not reopen job (${response.status}). Check job history.`);
  const job = await response.json();
  signal.throwIfAborted();
  if (job.job_id !== jobId || !['PENDING', 'PROCESSING', 'COMPLETED', 'FAILED', 'CANCELLED'].includes(job.status)) {
    throw new Error('Cannot confirm job state. Check job history.');
  }
  return job;
}

export async function findSubmission(base, headers, id, signal) {
  for (const delay of [0, 250, 750, 1500]) {
    if (delay) await new Promise(resolve => setTimeout(resolve, delay));
    signal.throwIfAborted();
    let response, payload;
    try {
      response = await fetch(`${base}/api/submissions/${id}`, { headers, signal });
      if (response.ok) payload = await response.json();
    } catch {
      signal.throwIfAborted();
      continue;
    }
    signal.throwIfAborted();
    if (response.ok) {
      if (!validId(payload?.job_id)) throw new Error('Invalid job ID returned by Studio');
      return payload;
    }
    if (response.status === 409) throw new Error(`Submission ${id} needs receipt repair. Contact the operator before retrying.`);
    if (response.status === 401 || response.status === 403) break;
  }
  throw new Error(`Could not confirm submission ${id}. Check job history before trying again.`);
}

export async function submitSpecialist(base, headers, form, controller) {
  const { signal } = controller;
  const id = crypto.randomUUID().replaceAll('-', '');
  controller.submissionId = id;
  form.set('submission_id', id);
  try {
    sessionStorage.setItem(key(base), id);
  } catch {
    // Continue with in-memory recovery.
  }
  const route = 'process';
  let response;
  try {
    response = await fetch(`${base}/api/${route}`, { method: 'POST', headers, body: form, signal });
    if (response.ok) {
      const payload = await response.json();
      signal.throwIfAborted();
      if (validId(payload?.job_id)) return payload;
    }
  } catch {
    signal.throwIfAborted();
    return findSubmission(base, headers, id, signal);
  }
  if (response.ok || response.status >= 500) return findSubmission(base, headers, id, signal);
  forgetSubmission(base, id);
  delete controller.submissionId;
  const detail = (await response.json().catch(() => ({}))).detail;
  const reason = Array.isArray(detail)
    ? detail.map(item => `${item.loc?.at(-1) || 'Request'} — ${item.msg}`).join(', ')
    : detail;
  throw new Error(reason || `Submission failed (${response.status})`);
}
