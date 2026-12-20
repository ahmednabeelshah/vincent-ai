import { spawn } from "node:child_process";
import { readFileSync, existsSync } from "node:fs";
import { mkdtemp, mkdir, readFile, readdir, lstat, writeFile, unlink, rmdir, chmod, copyFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve, sep } from "node:path";
import { randomUUID } from "node:crypto";
import { executeCodingTask, isSafeRepositoryPath } from "../src/runtime/coding-executor.mjs";

const API = String(process.env.VINCENT_STUDIO_API_URL || "").replace(/\/+$/, "");
const CONTROLLER_SECRET = process.env.STUDIO_CONTROLLER_SECRET || "";
const TASK_ID = process.env.STUDIO_TASK_ID || "";
const MAX_CONTEXT_FILES = 120;
const MAX_CONTEXT_BYTES = 256 * 1024;
const TEXT_EXTENSIONS = new Set([
  ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".json", ".md", ".mdx",
  ".css", ".scss", ".html", ".htm", ".yml", ".yaml", ".py", ".go", ".rs",
  ".java", ".kt", ".rb", ".php", ".sh", ".sql", ".toml", ".xml", ".txt",
  ".c", ".h", ".cc", ".cpp", ".cs", ".swift", ".vue", ".svelte", ".graphql"
]);

function assertConfiguration() {
  if (!API || !/^https:\/\//i.test(API)) throw new Error("VINCENT_STUDIO_API_URL_MUST_BE_HTTPS");
  if (CONTROLLER_SECRET.length < 32) throw new Error("STUDIO_CONTROLLER_SECRET_MISSING_OR_WEAK");
  if (!TASK_ID || !/^[a-f0-9-]{36}$/i.test(TASK_ID)) throw new Error("STUDIO_TASK_ID_INVALID");
}

async function apiPost(route, body, timeoutMs = 20000) {
  const response = await fetch(API + route, {
    method: "POST",
    headers: {
      authorization: "Bearer " + CONTROLLER_SECRET,
      "content-type": "application/json",
      accept: "application/json"
    },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs)
  });
  let data;
  try { data = await response.json(); } catch { data = { error: "INVALID_CONTROLLER_RESPONSE" }; }
  if (!response.ok) throw new Error(data.error || "STUDIO_CONTROLLER_HTTP_" + response.status);
  return data;
}

function run(command, args, options = {}) {
  return new Promise((resolvePromise, reject) => {
    if (options.signal?.aborted) return reject(Object.assign(new Error("TASK_CANCELLED"), { code: "TASK_CANCELLED" }));
    const child = spawn(command, args, {
      cwd: options.cwd,
      detached: process.platform !== "win32",
      env: options.env || process.env,
      stdio: ["ignore", "pipe", "pipe"],
      shell: false,
      windowsHide: true
    });
    let stdout = "";
    let stderr = "";
    let settled = false;
    let stopError = null;
    let killTimer = null;
    const append = (target, chunk) => (target + chunk.toString("utf8")).slice(-20000);
    child.stdout.on("data", chunk => { stdout = append(stdout, chunk); });
    child.stderr.on("data", chunk => { stderr = append(stderr, chunk); });
    const finish = (error, code = null, signal = null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      if (killTimer) clearTimeout(killTimer);
      options.signal?.removeEventListener("abort", onAbort);
      if (error) reject(error);
      else resolvePromise({ code: code ?? 1, signal, stdout, stderr });
    };
    const terminate = error => {
      if (stopError || settled) return;
      stopError = error;
      if (process.platform !== "win32" && child.pid) { try { process.kill(-child.pid, "SIGTERM"); } catch {} }
      else child.kill("SIGTERM");
      killTimer = setTimeout(() => {
        if (process.platform !== "win32" && child.pid) { try { process.kill(-child.pid, "SIGKILL"); } catch {} }
        else child.kill("SIGKILL");
      }, 1500);
      killTimer.unref?.();
    };
    const onAbort = () => terminate(Object.assign(new Error("TASK_CANCELLED"), { code: "TASK_CANCELLED" }));
    const timeout = setTimeout(() => terminate(Object.assign(new Error("COMMAND_TIMEOUT"), { code: "COMMAND_TIMEOUT" })), options.timeoutMs || 30000);
    options.signal?.addEventListener("abort", onAbort, { once: true });
    if (options.signal?.aborted) onAbort();
    child.on("error", error => finish(stopError || error));
    child.on("close", (code, signal) => finish(stopError, code, signal));
  });
}

async function git(cwd, args, options = {}) {
  const result = await run("git", args, {
    cwd,
    timeoutMs: options.timeoutMs || 60000,
    env: {
      PATH: process.env.PATH || "/usr/bin:/bin",
      HOME: process.env.HOME || "/tmp",
      GIT_TERMINAL_PROMPT: "0",
      GIT_CONFIG_NOSYSTEM: "1",
      GIT_CONFIG_GLOBAL: "/dev/null"
    }
  });
  if (result.code !== 0) throw new Error("GIT_COMMAND_FAILED: " + args.join(" ") + "\n" + result.stderr.slice(-2000));
  return result.stdout.trim();
}

async function safeParents(root, relativePath) {
  const parts = relativePath.split("/");
  let current = root;
  for (const segment of parts.slice(0, -1)) {
    current = join(current, segment);
    try {
      const stat = await lstat(current);
      if (stat.isSymbolicLink() || !stat.isDirectory()) throw new Error("EDIT_PARENT_NOT_DIRECTORY");
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      await mkdir(current);
    }
  }
  return join(root, relativePath);
}

function isSafeTestPath(path) {
  if (typeof path !== "string" || !path || path.length > 240 || path.startsWith("/") || path.includes("\\") || path.includes("\0")) return false;
  const segments = path.split("/");
  if (segments.some(part => !part || part === "." || part === "..")) return false;
  if (/^\.git(?:\/|$)/i.test(path) || /^\.github\/(?:workflows|actions)(?:\/|$)/i.test(path) ||
      /^\.vercel(?:\/|$)/i.test(path) || /^\.cloudflare(?:\/|$)/i.test(path) ||
      /(^|\/)\.env(?!\.example$)(?:$|\.)/i.test(path) ||
      /(^|\/)\.npmrc$/i.test(path) || /(^|\/)\.netrc$/i.test(path) ||
      /(^|\/)(?:\.ssh|\.aws|\.kube|\.docker|\.config\/gcloud)(?:\/|$)/i.test(path) ||
      /(^|\/)(?:credentials?|service-account)(?:[^/]*\.json)?$/i.test(path) ||
      /(^|\/)(?:secrets?)(?:\/|$)/i.test(path) ||
      /(^|\/)(?:id_rsa|id_ed25519|authorized_keys)$/i.test(path) ||
      /(^|\/)(?:node_modules|\.next|\.turbo|dist|build|coverage|vendor|target|\.cache)(?:\/|$)/i.test(path) ||
      /\.(?:pem|key|p12|pfx|jks|keystore)$/i.test(path)) return false;
  return true;
}

async function copyTestWorkspace(source, target) {
  let fileCount = 0;
  let totalBytes = 0;
  async function visit(currentSource, currentTarget) {
    const entries = await readdir(currentSource, { withFileTypes: true });
    for (const entry of entries) {
      const sourcePath = join(currentSource, entry.name);
      const path = relative(source, sourcePath).split(sep).join("/");
      if (!isSafeTestPath(path)) continue;
      const stat = await lstat(sourcePath);
      if (stat.isSymbolicLink()) continue;
      if (stat.isDirectory()) {
        await mkdir(join(currentTarget, entry.name), { recursive: true });
        await visit(sourcePath, join(currentTarget, entry.name));
        continue;
      }
      if (!stat.isFile()) continue;
      if (++fileCount > 12000 || stat.size > 8 * 1024 * 1024 || totalBytes + stat.size > 512 * 1024 * 1024) {
        throw new Error("TEST_WORKSPACE_SIZE_LIMIT");
      }
      totalBytes += stat.size;
      await mkdir(currentTarget, { recursive: true });
      await copyFile(sourcePath, join(currentTarget, entry.name));
    }
  }
  await mkdir(target, { recursive: true });
  await visit(source, target);
  return { fileCount, totalBytes };
}

async function walkFiles(root, current = root, collected = []) {
  const entries = await readdir(current, { withFileTypes: true });
  for (const entry of entries) {
    if (collected.length >= 1200) break;
    const absolute = join(current, entry.name);
    const path = relative(root, absolute).split(sep).join("/");
    if (entry.isSymbolicLink() || !isSafeRepositoryPath(path)) continue;
    if (entry.isDirectory()) {
      if ([".git", "node_modules", ".next", "dist", "build", "coverage", "vendor", "target"].includes(entry.name)) continue;
      await walkFiles(root, absolute, collected);
      continue;
    }
    if (!entry.isFile()) continue;
    const ext = path.slice(path.lastIndexOf(".")).toLowerCase();
    if (!TEXT_EXTENSIONS.has(ext) && !["README", "LICENSE", "Dockerfile", "Makefile", "AGENTS.md"].includes(entry.name)) continue;
    const stat = await lstat(absolute);
    if (stat.size > 128 * 1024) continue;
    const content = await readFile(absolute, "utf8");
    if (content.includes("\0")) continue;
    collected.push({ path, content });
  }
  return collected;
}

async function repositoryInfo(repository, baseBranch) {
  const [owner, name] = repository.split("/");
  const repoResponse = await fetch("https://api.github.com/repos/" + encodeURIComponent(owner) + "/" + encodeURIComponent(name), {
    headers: { accept: "application/vnd.github+json", "x-github-api-version": "2022-11-28", "user-agent": "Vincent-Qwen-Studio" },
    signal: AbortSignal.timeout(12000)
  });
  if (!repoResponse.ok) throw new Error("GITHUB_REPOSITORY_LOOKUP_FAILED");
  const repo = await repoResponse.json();
  if (repo.private || repo.archived || repo.disabled) throw new Error("REPOSITORY_NOT_ELIGIBLE_FOR_PUBLIC_RUNNER");
  const branch = baseBranch || repo.default_branch;
  if (typeof branch !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._/-]{0,119}$/.test(branch) ||
      branch.includes("..") || branch.includes("//") || branch.endsWith("/") || branch.includes("@{")) {
    throw new Error("GITHUB_BASE_BRANCH_INVALID");
  }
  const refResponse = await fetch("https://api.github.com/repos/" + encodeURIComponent(owner) + "/" + encodeURIComponent(name) + "/git/ref/heads/" + branch.split("/").map(encodeURIComponent).join("/"), {
    headers: { accept: "application/vnd.github+json", "x-github-api-version": "2022-11-28", "user-agent": "Vincent-Qwen-Studio" },
    signal: AbortSignal.timeout(12000)
  });
  if (!refResponse.ok) throw new Error("GITHUB_BASE_BRANCH_LOOKUP_FAILED");
  const ref = await refResponse.json();
  if (!/^[a-f0-9]{40}$/i.test(ref.object?.sha || "")) throw new Error("GITHUB_BASE_SHA_INVALID");
  return { visibility: repo.visibility, archived: Boolean(repo.archived), defaultBranch: branch, headSha: ref.object.sha };
}

function commandPlan(files, root) {
  const paths = new Set(files.map(file => file.path));
  const commands = [];
  if (paths.has("package.json")) {
    let manifest;
    try { manifest = JSON.parse(requireText(root, "package.json")); } catch { manifest = null; }
    if (manifest?.scripts?.test) {
      if (existsSync(join(root, "package-lock.json")) || existsSync(join(root, "npm-shrinkwrap.json"))) commands.push("npm ci --ignore-scripts");
      commands.push("npm test");
    }
    if (manifest?.scripts?.build) commands.push("npm run build");
  }
  if (!commands.length && (paths.has("pyproject.toml") || paths.has("pytest.ini") || paths.has("tox.ini"))) commands.push("python -m pytest -q");
  if (paths.has("go.mod")) commands.push("go test ./...");
  if (paths.has("Cargo.toml")) commands.push("cargo test --offline");
  return [...new Set(commands)];
}

function requireText(root, path) {
  // This helper exists to keep manifest parsing inside the trusted runner process.
  return readFileSync(join(root, path), "utf8");
}

const COMMANDS = Object.freeze({
  "npm ci --ignore-scripts": ["npm", ["ci", "--ignore-scripts"]],
  "npm test": ["npm", ["test"]],
  "npm run build": ["npm", ["run", "build"]],
  "npm run lint": ["npm", ["run", "lint"]],
  "npm run typecheck": ["npm", ["run", "typecheck"]],
  "node --test": ["node", ["--test"]],
  "python -m pytest -q": ["python", ["-m", "pytest", "-q"]],
  "pytest -q": ["pytest", ["-q"]],
  "go test ./...": ["go", ["test", "./..."]],
  "cargo test --offline": ["cargo", ["test", "--offline"]]
});

async function runAsUnprivilegedUser(root, command, timeoutMs, signal, testHome) {
  const [executable, args] = COMMANDS[command] || [];
  if (!executable) throw new Error("TEST_COMMAND_NOT_ALLOWED");
  const nobody = await run("id", ["-u", "nobody"], { timeoutMs: 5000 });
  const group = await run("id", ["-g", "nobody"], { timeoutMs: 5000 });
  if (nobody.code !== 0 || group.code !== 0) throw new Error("TEST_SANDBOX_UNAVAILABLE");
  const uid = Number(nobody.stdout.trim()), gid = Number(group.stdout.trim());
  const changed = await run("sudo", ["-n", "chown", "-R", uid + ":" + gid, root], { timeoutMs: 30000 });
  if (changed.code !== 0) throw new Error("TEST_SANDBOX_UNAVAILABLE");
  await chmod(root, 0o755);
  await mkdir(testHome, { recursive: true });
  const homeChange = await run("sudo", ["-n", "chown", "-R", uid + ":" + gid, testHome], { timeoutMs: 5000 });
  if (homeChange.code !== 0) throw new Error("TEST_SANDBOX_UNAVAILABLE");
  const env = [
    "PATH=" + (process.env.PATH || "/usr/local/bin:/usr/bin:/bin"),
    "HOME=" + testHome,
    "CI=true",
    "NODE_ENV=test",
    "GIT_TERMINAL_PROMPT=0",
    "npm_config_ignore_scripts=true",
    "npm_config_audit=false",
    "npm_config_fund=false"
  ];
  const result = await run("sudo", ["-n", "-u", "nobody", "-H", "--", "env", "-i", ...env, executable, ...args], {
    cwd: root,
    timeoutMs,
    signal,
    env: { PATH: process.env.PATH || "/usr/bin:/bin", HOME: process.env.HOME || "/tmp" }
  });
  const restored = await run("sudo", ["-n", "chown", "-R", process.getuid() + ":" + process.getgid(), root], {
    timeoutMs: 30000,
    env: { PATH: process.env.PATH || "/usr/bin:/bin", HOME: process.env.HOME || "/tmp" }
  });
  if (restored.code !== 0) throw new Error("TEST_SANDBOX_RESTORE_FAILED");
  return result;
}

async function main() {
  assertConfiguration();
  const leaseResult = await apiPost("/internal/tasks/lease", { taskId: TASK_ID, leaseMs: 300000 });
  const lease = leaseResult.leased;
  if (!lease?.task || !lease.leaseToken) {
    console.log("No eligible queued task lease was available.");
    return;
  }
  const task = lease.task;
  const leaseToken = lease.leaseToken;
  const workRoot = await mkdtemp(join(tmpdir(), "vincent-studio-task-"));
  const testHome = join(tmpdir(), "vincent-studio-test-home-" + randomUUID());
  const testRoot = join(tmpdir(), "vincent-studio-test-workspace-" + randomUUID());
  const abortController = new AbortController();
  const hardStop = setTimeout(() => abortController.abort(), 18 * 60 * 1000);
  let heartbeatTimer = null;
  let repoRoot = null;
  let baseSha = null;

  const adapters = {
    repository: {
      async inspect({ repository }) {
        const info = await repositoryInfo(repository, task.baseBranch);
        baseSha = info.headSha;
        repoRoot = join(workRoot, "repository");
        await git(workRoot, ["clone", "--quiet", "--filter=blob:none", "--no-checkout", "--depth=1", "--branch", info.defaultBranch, "https://github.com/" + repository + ".git", repoRoot]);
        await git(repoRoot, ["fetch", "--quiet", "--depth=1", "origin", info.headSha]);
        await git(repoRoot, ["checkout", "--quiet", "--detach", info.headSha]);
        const actualHead = await git(repoRoot, ["rev-parse", "HEAD"]);
        if (actualHead !== info.headSha) throw new Error("REPOSITORY_CHECKOUT_SHA_MISMATCH");
        const files = await walkFiles(repoRoot);
        const contextFiles = [];
        let bytes = 0;
        for (const file of files) {
          const size = Buffer.byteLength(file.content, "utf8");
          if (size > 128 * 1024 || bytes + size > MAX_CONTEXT_BYTES || contextFiles.length >= MAX_CONTEXT_FILES) continue;
          contextFiles.push(file);
          bytes += size;
        }
        return { repository, ...info, files: contextFiles };
      }
    },
    branch: {
      async createIsolated({ branchName, baseSha }) {
        await git(repoRoot, ["checkout", "--quiet", "-b", branchName, baseSha]);
      },
      async applyEdits({ edits }) {
        if (!this.createdPaths) this.createdPaths = new Set();
        await git(repoRoot, ["reset", "--hard", baseSha]);
        await git(repoRoot, ["clean", "-fdx"]);
        for (const edit of edits) {
          if (!isSafeRepositoryPath(edit.path)) throw new Error("EDIT_PATH_NOT_ALLOWED");
          const target = await safeParents(repoRoot, edit.path);
          try {
            const stat = await lstat(target);
            if (stat.isSymbolicLink() || !stat.isFile()) throw new Error("EDIT_TARGET_NOT_REGULAR_FILE");
          } catch (error) {
            if (error.code !== "ENOENT") throw error;
          }
          if (edit.operation === "delete") { await unlink(target); this.createdPaths.delete(edit.path); }
          else {
            const alreadyCreated = this.createdPaths.has(edit.path);
            await writeFile(target, edit.content, { encoding: "utf8", flag: edit.operation === "create" && !alreadyCreated ? "wx" : "w" });
            if (edit.operation === "create") this.createdPaths.add(edit.path);
            await git(repoRoot, ["add", "--intent-to-add", "--", edit.path]).catch(() => {});
          }
        }
      },
      async diff() {
        return await git(repoRoot, ["diff", "--no-ext-diff", "--no-renames", "--unified=3"]);
      },
      async rollback({ baseSha: revision }) {
        await git(repoRoot, ["reset", "--hard", revision]);
        await git(repoRoot, ["clean", "-fdx"]);
        this.createdPaths?.clear();
      }
    },
    model: {
      async generate(input) {
        const content = JSON.stringify({
          task: input.taskPrompt,
          repository: input.repository,
          baseSha: input.baseSha,
          files: input.sourceFiles,
          previousEdits: input.previousEdits,
          testFailure: input.failure,
          attempt: input.attempt
        });
        const response = await apiPost("/internal/inference", {
          taskId: task.id,
          ownerId: task.ownerId,
          leaseToken,
          max_tokens: 4096,
          messages: [
            { role: "system", content: input.systemPrompt },
            { role: "user", content }
          ]
        }, 100000);
        return response.content;
      }
    },
    tests: {
      async plan({ files }) {
        const commands = commandPlan(files, repoRoot);
        for (const command of commands) if (!COMMANDS[command]) throw new Error("TEST_COMMAND_NOT_ALLOWED");
        return commands;
      },
      async run({ commands, timeoutMs, signal, edits }) {
        if (heartbeatTimer) clearInterval(heartbeatTimer);
        heartbeatTimer = setInterval(() => {
          apiPost("/internal/tasks/heartbeat", { taskId: task.id, leaseToken, leaseMs: 300000 })
            .catch(() => abortController.abort());
        }, 30000);
        heartbeatTimer.unref?.();
        let output = "";
        const receipts = [];
        const perCommand = Math.max(30000, Math.floor(timeoutMs / Math.max(1, commands.length)));
        try {
          await copyTestWorkspace(repoRoot, testRoot);
          for (const command of commands) {
            if (signal?.aborted || abortController.signal.aborted) throw Object.assign(new Error("TASK_CANCELLED"), { code: "TASK_CANCELLED" });
            const result = await runAsUnprivilegedUser(testRoot, command, perCommand, abortController.signal, testHome);
            const combined = (result.stdout + "\n" + result.stderr).slice(-16000);
            output = (output + "\n$ " + command + "\n" + combined).slice(-16000);
            receipts.push({ command, exitCode: result.code, output: combined });
            if (result.code !== 0) return { supported: true, ok: false, exitCode: result.code, summary: command + " failed.", log: output, commands: receipts.map(x => x.command) };
          }
          return { supported: true, ok: true, exitCode: 0, summary: "All permitted test/build commands passed.", log: output, commands: receipts.map(x => x.command) };
        } finally {
          if (heartbeatTimer) clearInterval(heartbeatTimer);
          heartbeatTimer = null;
          await run("sudo", ["-n", "chown", "-R", process.getuid() + ":" + process.getgid(), testRoot], {
            timeoutMs: 30000,
            env: { PATH: process.env.PATH || "/usr/bin:/bin", HOME: process.env.HOME || "/tmp" }
          }).catch(() => {});
          await run("sudo", ["-n", "chown", "-R", process.getuid() + ":" + process.getgid(), testHome], {
            timeoutMs: 5000,
            env: { PATH: process.env.PATH || "/usr/bin:/bin", HOME: process.env.HOME || "/tmp" }
          }).catch(() => {});
          // Tests execute against a disposable copy without .git, deployment secrets or
          // controller credentials. Discard it and reconstruct the trusted edit manifest.
          await rmSafe(testRoot);
          await git(repoRoot, ["reset", "--hard", baseSha]);
          await git(repoRoot, ["clean", "-fdx"]);
          await adapters.branch.applyEdits({ edits, replace: true });
        }
      }
    },
    lease: {
      async heartbeat({ taskId }) {
        return apiPost("/internal/tasks/heartbeat", { taskId, leaseToken, leaseMs: 300000 });
      }
    },
    persistence: {
      async loadCheckpoint({ taskId, ownerId }) {
        const data = await apiPost("/internal/tasks/get", { taskId, ownerId });
        return data.checkpoint || null;
      },
      async progress({ taskId, ownerId, stage, progress, message }) {
        return apiPost("/internal/tasks/progress", { taskId, ownerId, leaseToken, stage, progress, message });
      },
      async saveCheckpoint({ taskId, ownerId, leaseToken: token, checkpoint }) {
        return apiPost("/internal/tasks/checkpoint", {
          taskId, ownerId, leaseToken: token, repository: checkpoint.repository, checkpoint
        });
      },
      async complete({ taskId, ownerId, leaseToken: token, status, result, errorCode }) {
        return apiPost("/internal/tasks/complete", {
          taskId, ownerId, leaseToken: token, status, result, errorCode, resultSummary: result?.summary
        });
      }
    }
  };

  try {
    const result = await executeCodingTask({
      task,
      leaseToken,
      adapters,
      signal: abortController.signal,
      maxRepairs: 2,
      testTimeoutMs: 4 * 60 * 1000
    });
    console.log(JSON.stringify({
      taskId: task.id,
      status: result.status,
      branchName: result.branchName || null,
      verification: result.verification || null,
      summary: result.summary || null
    }));
    if (result.status === "failed") process.exitCode = 1;
  } finally {
    clearTimeout(hardStop);
    if (heartbeatTimer) clearInterval(heartbeatTimer);
    if (repoRoot) await run("sudo", ["-n", "chown", "-R", process.getuid() + ":" + process.getgid(), repoRoot], { timeoutMs: 30000 }).catch(() => {});
    await run("sudo", ["-n", "chown", "-R", process.getuid() + ":" + process.getgid(), testHome], { timeoutMs: 5000 }).catch(() => {});
    await rmSafe(testRoot);
    await rmSafe(workRoot);
    await rmSafe(testHome);
  }
}

async function rmSafe(path) {
  if (!path || !path.startsWith(tmpdir() + sep)) return;
  const entries = await readdir(dirname(path)).catch(() => []);
  if (!entries.includes(path.split(sep).at(-1))) return;
  const result = await run("sudo", ["-n", "rm", "-rf", "--", path], { timeoutMs: 30000, env: { PATH: "/usr/bin:/bin", HOME: process.env.HOME || "/tmp" } });
  if (result.code !== 0) {
    await chmod(path, 0o755).catch(() => {});
    await rmdir(path).catch(() => {});
  }
}

main().catch(error => {
  console.error(JSON.stringify({ error: error.code || error.message || "CODING_WORKER_FAILED" }));
  process.exitCode = 1;
});
