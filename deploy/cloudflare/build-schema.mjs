// Run from any directory: node deploy/cloudflare/build-schema.mjs
import { readFile, writeFile } from "node:fs/promises";
const raw=await readFile(new URL("../../docs/contracts/vincent.rupaiyya.advisory.v1.schema.json",import.meta.url),"utf8");
await writeFile(new URL("./advisory-schema.mjs",import.meta.url),"export default "+JSON.stringify(JSON.parse(raw))+";\n");
