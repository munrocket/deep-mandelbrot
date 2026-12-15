/**
 * Shared TLS cert helpers for HTTPS static serve + livereload.
 * Prefers mkcert (trusted locally). Falls back to openssl self-signed.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync, execSync } = require('child_process');

const ROOT = path.join(__dirname, '..');
const CERT_DIR = path.join(ROOT, '.certs');
const KEY_PATH = path.join(CERT_DIR, 'key.pem');
const CERT_PATH = path.join(CERT_DIR, 'cert.pem');
const HOSTS_PATH = path.join(CERT_DIR, 'hosts.txt');

function localIPv4s() {
  const ips = [];
  for (const nets of Object.values(os.networkInterfaces())) {
    for (const net of nets || []) {
      const family = net.family;
      if ((family === 'IPv4' || family === 4) && !net.internal) {
        ips.push(net.address);
      }
    }
  }
  return ips;
}

function certHosts() {
  return ['localhost', '127.0.0.1', '::1', ...localIPv4s()];
}

function which(cmd) {
  try {
    return execSync(`command -v ${cmd}`, { encoding: 'utf8' }).trim();
  } catch {
    return null;
  }
}

/**
 * Ensure .certs/key.pem + cert.pem cover current LAN IPs.
 * @returns {{ trusted: boolean, keyPath: string, certPath: string }}
 */
function ensureCerts() {
  const hosts = certHosts();
  const hostsKey = hosts.join('\n');
  const fresh =
    fs.existsSync(KEY_PATH) &&
    fs.existsSync(CERT_PATH) &&
    fs.existsSync(HOSTS_PATH) &&
    fs.readFileSync(HOSTS_PATH, 'utf8') === hostsKey;

  if (fresh) {
    return {
      trusted: fs.existsSync(path.join(CERT_DIR, 'mkcert')),
      keyPath: KEY_PATH,
      certPath: CERT_PATH,
    };
  }

  fs.mkdirSync(CERT_DIR, { recursive: true });

  const mkcert = which('mkcert');
  if (mkcert) {
    try {
      execFileSync(
        mkcert,
        ['-key-file', KEY_PATH, '-cert-file', CERT_PATH, ...hosts],
        { stdio: 'ignore' }
      );
      fs.writeFileSync(path.join(CERT_DIR, 'mkcert'), '1');
      fs.writeFileSync(HOSTS_PATH, hostsKey);
      console.log(`Created mkcert TLS cert for: ${hosts.join(', ')}`);
      return { trusted: true, keyPath: KEY_PATH, certPath: CERT_PATH };
    } catch (err) {
      console.warn('mkcert failed, falling back to openssl:', err.message || err);
    }
  }

  const altNames = [
    'DNS:localhost',
    'IP:127.0.0.1',
    ...localIPv4s().map((ip) => `IP:${ip}`),
  ].join(',');

  const confPath = path.join(CERT_DIR, 'openssl.cnf');
  fs.writeFileSync(
    confPath,
    [
      '[req]',
      'distinguished_name = req_distinguished_name',
      'x509_extensions = v3_req',
      'prompt = no',
      '[req_distinguished_name]',
      'CN = localhost',
      '[v3_req]',
      'keyUsage = digitalSignature, keyEncipherment',
      'extendedKeyUsage = serverAuth',
      `subjectAltName = ${altNames}`,
      '',
    ].join('\n')
  );

  execFileSync(
    'openssl',
    [
      'req',
      '-x509',
      '-newkey',
      'rsa:2048',
      '-nodes',
      '-keyout',
      KEY_PATH,
      '-out',
      CERT_PATH,
      '-days',
      '825',
      '-config',
      confPath,
    ],
    { stdio: 'ignore' }
  );
  fs.rmSync(path.join(CERT_DIR, 'mkcert'), { force: true });
  fs.writeFileSync(HOSTS_PATH, hostsKey);
  console.log(`Created self-signed cert in .certs/ (SANs: ${altNames})`);
  return { trusted: false, keyPath: KEY_PATH, certPath: CERT_PATH };
}

module.exports = {
  CERT_DIR,
  KEY_PATH,
  CERT_PATH,
  localIPv4s,
  ensureCerts,
};
