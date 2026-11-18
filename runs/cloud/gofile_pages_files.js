/**
 * File manager routes:
 *   /d/:contentId   any folder or file, by uuid or share code — THE
 *                   single browsing URL scheme (existing share links keep
 *                   working).
 *   /myfiles        bare redirect to the active account's root folder.
 *
 * The files route object is a thin shell: files/manager.js owns everything
 * else. In-place folder navigation (pushState) never re-mounts the route;
 * Back / Forward do (popstate → full re-render), served from the manager's
 * short listing cache.
 */
import { $ } from '../core/dom.js';
import { navigate } from '../core/navigation.js';
import { getActiveAccount } from '../accounts/accountStore.js';
import { accountsReady, initAccounts } from '../accounts/accountService.js';
import { FileManager } from '../files/manager.js';
import { skeletonTemplate, errorTemplate } from '../files/templates.js';

/** Factory: the single registration gets its own manager slot. */
export function createFilesRoute() {
  let manager = null;
  return {
    title: 'Files',
    description: 'Browse, upload, organize and share Gofile content.',
    // User content stays out of search indexes (noindex meta — the URL stays
    // crawlable so social-card crawlers can build link previews).
    robots: 'noindex',
    // The listing/gate arrives asynchronously: the manager flips the
    // page-done signal itself once a final state is on screen.
    deferPrerenderReady: true,
    render() {
      return '<div id="fm-root"></div>';
    },
    onMount(outlet, ctx) {
      manager = new FileManager({ root: $('#fm-root', outlet), params: ctx.params });
      manager.mount();
    },
    onUnmount() {
      manager?.destroy();
      manager = null;
    },
  };
}

/**
 * /myfiles — redirect-only route to the active account's root folder
 * (replace, so Back never lands on /myfiles and loops). The URL query is
 * preserved (?page/?filter deep links keep working through the hop).
 */
export function createMyfilesRedirect() {
  let destroyed = false;

  async function resolveAndRedirect(outlet) {
    await accountsReady;
    let account = getActiveAccount();
    if (!account) {
      // Boot settled without a usable account (API down, no cache): one
      // retry before showing the error state.
      try { await initAccounts(); } catch { /* the error state below handles it */ }
      account = getActiveAccount();
    }
    if (destroyed) return;
    if (account?.rootFolder) {
      navigate(`/d/${account.rootFolder}${location.search}`, { replace: true });
      return;
    }
    outlet.innerHTML = errorTemplate({ kind: 'transient' });
    outlet.querySelector('[data-action="retry"]')?.addEventListener('click', () => {
      outlet.innerHTML = skeletonTemplate();
      resolveAndRedirect(outlet);
    });
  }

  return {
    title: 'File Manager',
    description: 'Browse, upload, organize and share your Gofile content.',
    robots: 'noindex', // private entry point
    render() {
      return skeletonTemplate();
    },
    onMount(outlet) {
      destroyed = false;
      resolveAndRedirect(outlet);
    },
    onUnmount() {
      destroyed = true;
    },
  };
}
