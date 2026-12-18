// Offline inference and form contract using Node's standard library only.
const assert = require("node:assert/strict");
const html = require("node:fs").readFileSync("Vincent_Offline_Lab.html","utf8");
const vm = require("node:vm");
function element() {
  return {value:"",textContent:"",children:[],append(c){this.children.push(c)},
    replaceChildren(){this.children=[]},classList:{toggle(){}}};
}
const els = {},nav=[element(),element(),element()],sections=[element(),element(),element()];
function get(id) {return els[id] ||= element()}
get("task").value="trading";
get("phrase").value="keep unique then sort descending then double values";
get("xs").value="3, 1, 3, -2";
get("examples").value=html.match(/id="examples">([^<]+)/)[1];
get("query").value="8, 3";
const doc={getElementById:get,createElement:element,querySelector:()=>get("article"),
  querySelectorAll:s=>s==="nav button"?nav:s==="section"?sections:get("fields").children.map(l=>l.children[0])};
const script=html.split("<script>")[1].split("</script>")[0];
const ctx=vm.createContext({document:doc});
vm.runInContext(script,ctx,{timeout:3000});
for(const [task,want] of Object.entries({trading:19,motion:38,inventory:7,routing:4,composition:14})) {
  get("task").value=task;get("task").onchange();
  assert.equal(Number(get("value").textContent),want);
}
nav[1].onclick();
assert.equal(get("value").textContent,"[6, 2, -4]");
assert.ok(vm.runInContext("allowed.every((p,i)=>instruction(p)===language.ops[Math.floor(i/3)])",ctx));
nav[2].onclick();
assert.equal(Number(get("value").textContent),27);
get("examples").value=get("examples").value.replace("9,4,39","9,4,38");
get("go").onclick();
assert.match(get("detail").textContent,/withheld/);
console.log("PORTABLE_OK 5 models, 36 phrases, sequence, discovery, rejection");
