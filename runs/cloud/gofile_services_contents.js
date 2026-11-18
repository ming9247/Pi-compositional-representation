/**
 * Contents API — folders, files, recycle bin. Every function takes the
 * account token explicitly (the file manager picks the active account's).
 */
import { apiFetch, ApiError, LONG_OPERATION_TIMEOUT_MS } from './api.js';
import { generateWT } from '../core/wt.js';

/** True when the failure is the premium gate (upsell, not an error state). */
export const isPremiumRequired = (error) => error instanceof ApiError && error.apiStatus === 'error-notPremium';

export const SORT_FIELDS = ['createTime', 'name', 'size', 'mimetype', 'recycleDeletedAt'];

/**
 * Fetch a folder (or file) with its children. Access gates are NOT errors:
 * a 200 response can carry `data.canAccess === false` (+ `password`/
 * `passwordStatus`/`expire`/`public` markers) and the caller renders the
 * matching gate state. `password` is the sha256 of the folder password;
 * `metadata` carries pagination info when pageSize > 0.
 */
export async function getFolder(token, contentId, { filter, page = 1, pageSize = 100, sortField = 'name', sortDirection = 1, password } = {}) {
  const query = new URLSearchParams({
    page: String(page),
    pageSize: String(pageSize),
    sortField,
    sortDirection: String(sortDirection),
  });
  if (filter) query.set('contentFilter', filter);
  if (password) query.set('password', password);

  const wt = await generateWT(token);
  const result = await apiFetch(`/contents/${encodeURIComponent(contentId)}?${query}`, {
    token,
    envelope: true,
    headers: { 'X-Website-Token': wt, 'X-BL': navigator.language || '' },
  });
  return { data: result.data, metadata: result.metadata ?? {} };
}

export function createFolder(token, parentFolderId, folderName, isPublic = false) {
  return apiFetch('/contents/createfolder', {
    method: 'POST',
    token,
    body: { parentFolderId, folderName, public: isPublic },
  });
}

/**
 * PUT /contents/:id/update — single-attribute update. Attribute names:
 * 'name' | 'public' | 'password' | 'expiry' | 'tags' | 'description' | 'modTime'
 * (the API attribute is 'expiry' while the stored field is 'expire').
 * For expiry, deleteAfterExpiry explicitly opts premium owners into permanent deletion.
 * Omission defaults to keeping premium content; clearing expiry clears deletion consent.
 */
export function updateContent(token, contentId, attribute, attributeValue, { recursive = false, deleteAfterExpiry } = {}) {
  return apiFetch(`/contents/${encodeURIComponent(contentId)}/update`, {
    method: 'PUT',
    token,
    body: { attribute, attributeValue, recursive, ...(attribute === 'expiry' && deleteAfterExpiry !== undefined ? { deleteAfterExpiry } : {}) },
    // recursive:true walks all descendants (setPublicRecursive) — the only slow case
    timeout: recursive ? LONG_OPERATION_TIMEOUT_MS : undefined,
  });
}

/** DELETE /contents — id list; `proof` is required for non-owner (cleaner) deletes. */
export function deleteContents(token, contentsIds, proof) {
  const body = { contentsId: contentsIds.join(',') };
  if (proof) body.proof = proof;
  // Whole subtrees are deleted server-side; a large batch can take minutes.
  return apiFetch('/contents', { method: 'DELETE', token, body, timeout: LONG_OPERATION_TIMEOUT_MS });
}

/** POST /contents/copy — premium. Copies ids into folderId (must be owned). */
export function copyContents(token, contentsIds, folderId) {
  return apiFetch('/contents/copy', {
    method: 'POST',
    token,
    body: { contentsId: contentsIds.join(','), folderId },
    timeout: LONG_OPERATION_TIMEOUT_MS,
  });
}

/** PUT /contents/move — premium. Moves ids into folderId (source + dest owned). */
export function moveContents(token, contentsIds, folderId) {
  return apiFetch('/contents/move', {
    method: 'PUT',
    token,
    body: { contentsId: contentsIds.join(','), folderId },
    timeout: LONG_OPERATION_TIMEOUT_MS,
  });
}

/** POST /contents/import — premium. Copies foreign content into the account root. */
export function importContents(token, contentsIds, password) {
  const body = { contentsId: contentsIds.join(',') };
  if (password) body.password = password;
  return apiFetch('/contents/import', { method: 'POST', token, body, timeout: LONG_OPERATION_TIMEOUT_MS });
}

export function restoreContents(token, contentsIds) {
  return apiFetch('/contents/restore', { method: 'PUT', token, body: { contentsId: contentsIds.join(',') }, timeout: LONG_OPERATION_TIMEOUT_MS });
}

export function emptyRecycleBin(token) {
  return apiFetch('/contents/recycle', { method: 'DELETE', token, timeout: LONG_OPERATION_TIMEOUT_MS });
}

/** DELETE /contents/removerecycle — disable the recycle bin (must hold no <24h items). */
export function removeRecycleBin(token) {
  return apiFetch('/contents/removerecycle', { method: 'DELETE', token, timeout: LONG_OPERATION_TIMEOUT_MS });
}

export function setupRecycleBin(token) {
  return apiFetch('/contents/setuprecycle', { method: 'POST', token });
}

/**
 * POST /contents/:id/directlinks — premium. `isReqLink: true` yields a
 * short-lived ZIP link (requester pays the traffic); `false` a persistent
 * link with restrictions. `expireTime` is epoch seconds (the API's "never"
 * sentinel is 4102444800) and `contentIdsToZip` must be a comma string.
 */
export function createDirectLink(token, contentId, { contentIdsToZip, expireTime, isReqLink = true, password, sourceIpsAllowed, domainsAllowed, domainsBlocked, auth } = {}) {
  const body = { expireTime, isReqLink };
  if (contentIdsToZip?.length) body.contentIdsToZip = Array.isArray(contentIdsToZip) ? contentIdsToZip.join(',') : contentIdsToZip;
  if (password) body.password = password;
  if (sourceIpsAllowed !== undefined) body.sourceIpsAllowed = sourceIpsAllowed;
  if (domainsAllowed !== undefined) body.domainsAllowed = domainsAllowed;
  if (domainsBlocked !== undefined) body.domainsBlocked = domainsBlocked;
  if (auth !== undefined) body.auth = auth;
  return apiFetch(`/contents/${encodeURIComponent(contentId)}/directlinks`, { method: 'POST', token, body });
}

/**
 * PUT /contents/:id/directlinks/:directLinkId — premium. PATCH semantics:
 * an omitted field keeps its current value, an empty array clears it.
 */
export function updateDirectLink(token, contentId, directLinkId, { expireTime, sourceIpsAllowed, domainsAllowed, domainsBlocked, auth } = {}) {
  const body = {};
  if (expireTime !== undefined) body.expireTime = expireTime;
  if (sourceIpsAllowed !== undefined) body.sourceIpsAllowed = sourceIpsAllowed;
  if (domainsAllowed !== undefined) body.domainsAllowed = domainsAllowed;
  if (domainsBlocked !== undefined) body.domainsBlocked = domainsBlocked;
  if (auth !== undefined) body.auth = auth;
  return apiFetch(`/contents/${encodeURIComponent(contentId)}/directlinks/${encodeURIComponent(directLinkId)}`, { method: 'PUT', token, body });
}

export function deleteDirectLink(token, contentId, directLinkId) {
  return apiFetch(`/contents/${encodeURIComponent(contentId)}/directlinks/${encodeURIComponent(directLinkId)}`, { method: 'DELETE', token });
}

/** GET /contents/search — premium (walks the tree server-side). */
export function searchContents(token, { contentId, searchedString, createTimeFrom, createTimeTo }) {
  const query = new URLSearchParams({ contentId, searchedString });
  if (createTimeFrom) query.set('createTimeFrom', String(createTimeFrom));
  if (createTimeTo) query.set('createTimeTo', String(createTimeTo));
  return apiFetch(`/contents/search?${query}`, { token, timeout: LONG_OPERATION_TIMEOUT_MS });
}
