// Local smoke tests for the course picker. No platform or transcript requests.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = name => fs.readFileSync(path.join(__dirname, name), "utf8");
const html = read("本機課表.html");
const urls = Array.from(read("README.md").matchAll(/https:\/\/www\.youtube\.com\/watch\?v=[\w-]{11}/g), m=>m[0]);
const js = html.split("<script>")[1].split("</script>")[0];
const beforeUI = js.slice(0,js.indexOf('lessons.forEach((a,i)=>$("course").add'));
const env = vm.createContext({}, {codeGeneration:{strings:false,wasm:false}});
const run = s => vm.runInContext(s, env, {timeout:2000});
run(beforeUI);
assert.equal(urls.length,33);
assert.equal(new Set(urls).size,33);
assert.deepEqual(Array.from(run("lessons.map(lessonURL)")),urls);
assert.deepEqual(Array.from(run("lessons.map(x=>x.level)")).reduce((counts,key)=>{
    counts[key]=(counts[key]||0)+1;return counts;
},{}),{"初階":5,"中階":6,"高階":21,"補充":1});
for(const [text,count,reversed] of [
    ["0:03\na\n[00:04] b\n1:03:04文字",3,false],
    ["1\n00:01:09,015 --> 00:01:30,750\nc",1,false],
    ["WEBVTT\n\n02:12.500 --> 02:14.780\nd",1,false],
    ["1:13:00\ne\n0:40\nf",2,true],
    ["7:78 g\n3:60:15 h\n文字",0,false],
]){
    const check=run("timestamps("+JSON.stringify(text)+")");
    assert.equal(check.count,count);assert.equal(check.reversed,reversed);
}
run('data[1]="0:00 ·甲";data[32]="0:01 ·乙"');
const single=run("exportText([1])"),both=run("exportText([1,32])");
assert.ok(single.includes(urls[1])&&single.includes("·甲")&&!single.includes("·乙"));
assert.ok(both.includes(urls[32])&&both.includes("·乙")&&both.startsWith(single));
assert.ok(html.includes("connect-src 'none'"));
const template = read("影片分工.md").split("# DDQT 影片總表")[1].split("```")[0];
const rows = template.split("\n").filter(line=>/^\| \d{2} \|/.test(line));
const notes = Array.from(read("README.md").matchAll(/\]\(([^)]+\.md)\) \| \[YouTube\]/g), m=>m[1]);
assert.equal(rows.length,33);
assert.equal(new Set(notes).size,33);
for(const [i, row] of rows.entries()){
    const n=String(i+1).padStart(2,"0"), id=urls[i].split("v=")[1];
    const cells=row.split("|").slice(1,-1).map(x=>x.trim());
    assert.deepEqual(cells,[n,"`"+id+"`","未知","未處理","—","—","["+n+"]("+notes[i]+")","—"]);
    assert.ok(read(notes[i]).includes(urls[i]));
}
console.log("33 unique links, batch summaries, 5 timing formats and both export scopes verified.");
