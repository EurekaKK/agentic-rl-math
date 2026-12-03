// 给 Colab MCP 重新授权（绕开 `pi mcp login` 的「Already signed in」误报）。
//
//   node scripts/colab/login_colab.mjs
//
// 为什么会误报：Colab MCP 的 initialize / tools/list 不需要鉴权，只要 tools/call 才 401，
// 而 `pi mcp login` 先连一次、连上就认为已登录、直接退出。所以这里直接调 pi 自己的
// signInMcpServer（PKCE + loopback 回调），跳过那次「先连一次」的判断。
//
// client_id / client_secret 从 ~/.pi/agent/mcp.json 的 oauth 段读，仓库里不留密钥。
// 首次授权后 refresh_token 会写进 ~/.pi/agent/mcp-auth.json，之后自动续期。
import { execFile } from "node:child_process";
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const PI = join(
  homedir(),
  ".pi/agent/install/releases/1.7.0/node_modules/@earendil-works/pi-coding-agent",
);
const { McpOAuthCredentialStore, signInMcpServer } = await import(
  `${PI}/dist/extensions/mcp/oauth.js`
);

const config = JSON.parse(readFileSync(join(homedir(), ".pi/agent/mcp.json"), "utf8"));
const entry = config.mcpServers.colab;
const serverUrl = entry.url;
const settings = {
  clientId: entry.oauth.clientId,
  clientSecret: entry.oauth.clientSecret,
  scope: entry.oauth.scope,
  callbackPort: entry.oauth.callbackPort,
};

const store = new McpOAuthCredentialStore();
await signInMcpServer({
  serverUrl,
  store: store.forServer("colab", serverUrl),
  settings,
  prompt: {
    showAuthorizationUrl(url) {
      console.log("AUTH_URL " + url.href);
      execFile("open", [url.href], () => {});
    },
    // 只用 loopback 回调；不提供粘贴入口，让浏览器的回调赢下 race。
    promptForRedirectUrl: () => new Promise(() => {}),
  },
  signal: AbortSignal.timeout(600_000),
});

const tokens = store.forServer("colab", serverUrl).load()?.tokens ?? {};
console.log(
  "OK access=" +
    (tokens.access_token ? tokens.access_token.slice(0, 10) + "..." : "MISSING") +
    " expires_in=" + tokens.expires_in +
    " refresh_token=" + (tokens.refresh_token ? "yes" : "NO"),
);
