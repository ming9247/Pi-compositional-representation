/**
 * Capability model — single source of truth for what the viewer can do
 * in/with the current folder.
 *
 * Two folder contexts: standard (regular folders) and recycle (the bin and
 * recycled folders inside it — read-only except restore / permanent delete).
 * Everything derives from the API's own payload flags (isOwner, canAccess)
 * and account.tier.
 */

export function folderCapabilities(folder, account) {
  const isOwner = folder?.isOwner === true;
  const isCleaner = account?.isCleaner === true || account?.isModerator === true;
  const isRoot = folder?.isRoot === true;
  const inRecycle = folder?.isRecycle === true || folder?.recycleDeletedAt != null;
  const isRecycleRoot = folder?.isRecycle === true;
  const premium = account?.tier === 'premium';

  if (inRecycle) {
    return {
      context: 'recycle',
      isOwner,
      isRecycleRoot,
      // creation / sharing are meaningless inside the bin
      canUpload: false,
      canCreateFolder: false,
      canShare: false,
      canManageAccess: false,
      canEditDescription: false,
      canEditTags: false,
      canManageDirectLinks: false,
      canImport: false,
      canCopy: false,
      canMove: false,
      canPaste: false,
      canRestore: isOwner,
      canRestoreFolder: isOwner && !isRecycleRoot, // restore THIS folder, not its contents
      canEmptyRecycle: isOwner && isRecycleRoot,
      canDisableRecycle: isOwner && isRecycleRoot,
      canDelete: isOwner, // permanent
      deleteMode: 'permanent',
      canDeleteSelf: false, // never the folder you're standing in
      canSearch: false,
      canFilter: true,
      canSort: true,
      sortFields: ['createTime', 'name', 'size', 'recycleDeletedAt'],
      canDownload: false,
      canReportAbuse: false,
      emptyTitle: 'Recycle bin is empty',
      emptyHint: 'Deleted items land here before their final removal.',
    };
  }

  return {
    context: 'standard',
    isOwner,
    isRecycleRoot: false,
    canUpload: isOwner,
    canCreateFolder: isOwner,
    canShare: isOwner,
    // Owner-only; the API rejects these on recycled content. Description
    // and access (public / password / expiry) are folder-only — files have
    // no share code.
    canManageAccess: isOwner,
    canEditDescription: isOwner,
    canEditTags: isOwner,
    canManageDirectLinks: isOwner, // premium-gated at click time (upsell)
    canImport: !isOwner,
    canCopy: isOwner,
    canMove: isOwner,
    canPaste: isOwner,
    canRestore: false,
    canRestoreFolder: false,
    canEmptyRecycle: false,
    canDisableRecycle: false,
    canDelete: isOwner || isCleaner,
    deleteMode: 'soft', // deletes go to the recycle bin when one exists
    canDeleteSelf: (isOwner || isCleaner) && !isRoot,
    // Rename of the current folder (header ⋯ menu); allowed on the root too
    // — the API has no isRoot guard on the name attribute.
    canRename: isOwner,
    canSearch: true, // the endpoint itself is premium-gated at call time
    canFilter: true,
    canSort: true,
    sortFields: ['createTime', 'name', 'size', 'mimetype'],
    canDownload: true, // files always; folder ZIP is premium-gated at call time
    canReportAbuse: !isOwner && folder?.canAccess === true,
    // Used by the UI to explain why copy/move/paste will upsell.
    premium,
    emptyTitle: isOwner ? 'This folder is empty' : 'No items to display',
    emptyHint: isOwner ? 'Upload files or create a subfolder to get started.' : '',
  };
}

export function itemCapabilities(item, account, folder) {
  const isOwner = item?.isOwner === true;
  const isCleaner = account?.isCleaner === true || account?.isModerator === true;
  const inRecycle = folder?.isRecycle === true || folder?.recycleDeletedAt != null;

  if (inRecycle) {
    return {
      canOpen: item?.type === 'folder',
      canPreview: false,
      canDownload: false,
      canImport: false,
      canShare: false,
      canManageAccess: false,
      canRename: false,
      canCopy: false,
      canMove: false,
      canRestore: isOwner,
      canDelete: isOwner, // permanent
      deleteLabel: 'Delete permanently',
      canEditDescription: false,
      canEditTags: false,
      canManageDirectLinks: false,
      canShowProperties: true,
    };
  }

  return {
    canOpen: true,
    canPreview: true, // further filtered by isPreviewable() at render time
    canDownload: true,
    canImport: !isOwner,
    // Files are shareable too (/d/{uuid}), with access inherited from the parent folder.
    canShare: isOwner,
    canManageAccess: isOwner && item?.type === 'folder',
    canEditDescription: isOwner && item?.type === 'folder',
    canEditTags: isOwner,
    canManageDirectLinks: isOwner,
    canRename: isOwner,
    canCopy: isOwner,
    canMove: isOwner,
    canRestore: false,
    canDelete: isOwner || isCleaner,
    deleteLabel: 'Delete',
    canShowProperties: true,
  };
}
