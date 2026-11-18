/**
 * Environment config, derived from the host. Production is strictly opt-in;
 * every other host is a non-production context, so a non-production
 * deployment can never touch production accounts by accident.
 *
 * This is the ONLY place the rule lives: the API base, upload URL and
 * canonical/OG URLs all derive from IS_PROD_HOST below.
 */
export const IS_PROD_HOST = location.hostname === 'gofile.io' || location.hostname === 'www.gofile.io';

/**
 * Origin for canonical links and absolute SEO URLs — always the production
 * origin, whatever host serves the page (non-production copies must never
 * present themselves as canonical).
 */
export const PROD_ORIGIN = 'https://gofile.io';

export const API_BASE_URL = IS_PROD_HOST ? 'https://api.gofile.io' : 'https://api-dev.gofile.io';

/**
 * Upload endpoint — same environment policy as the API above.
 *
 * This is the AUTOMATIC choice; the per-device upload-proxy preference
 * (My Profile -> Preferences, uploads/uploadRegions.js) can pin a regional
 * host instead. A pin is honored on EVERY host; only the automatic URL
 * follows the environment.
 */
export const UPLOAD_URL = IS_PROD_HOST
  ? 'https://upload.gofile.io/uploadfile'
  : 'https://upload-dev.gofile.io/uploadfile';

/**
 * The cookie must be set on the parent domain to be visible to subdomains:
 * `domain=gofile.<tld>;`, or '' where no parent domain exists (localhost).
 */
export function accountCookieDomain() {
  const match = location.hostname.match(/(?:^|\.)gofile\.(io|net)$/);
  return match ? `domain=gofile.${match[1]};` : '';
}
