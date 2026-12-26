// Optional Node.js check of the local worksheet, no browser, no network.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')
const read = name => fs.readFileSync(path.join(__dirname, name), 'utf8')
const page = read('成本試算.html')
const data = JSON.parse(page.match(/const historical = (.*)\n/)[1])
for (const year of ['2023', '2024']) {
  assert.deepEqual(data[year], JSON.parse(read('gold'+year+'.json')).seconds_apart)
}
const code = page.slice(page.indexOf('function grid('), page.indexOf('function plot('))
const {grid, scalp} = vm.runInNewContext(code + '\n({grid, scalp})', {}, {timeout:1000})
const near = (a,b) => assert.ok(Math.abs(a-b) < 1e-8, a+' != '+b)
let ng=0, nf=0
for(let r=0;r<=50;r++) for(let d=0;d<=12;d++)
  for(const m of [-0.005,0,0.02,0.1]) for(const e of [0,0.08,0.2]) {
    let gross=0, fees=0, turnover=0
    const trade = (qty,price,rate) => {
      gross-=qty*price
      fees+=Math.abs(qty)*price*rate/100
      turnover+=Math.abs(qty)*price
    }
    for(let i=0;i<r;i++){trade(1,99,m); trade(-1,100,m)}
    for(let i=1;i<=d;i++) trade(1,100-i,m)
    trade(-d,100-d,e)
    const result = grid(r,d,m,e,1.5)
    near(result.net,gross-fees-1.5)
    near(result.turnover,turnover)
    near(result.fees,fees)
    ng++
  }
for(let p=0;p<=100;p++) for(const w of [0.5,1,10])
  for(const l of [0.5,4,20]) for(const c of [0,0.05,0.4,3]) {
    const s=scalp(200,p,w,l,c)
    near((p*w-(100-p)*l-100*c)*2,s.total)
    near(s.be*(w-c)+(100-s.be)*(-l-c),0)
    nf++
  }
near(grid(10,5,0.02,0.08,0).net,-0.875)
near(scalp(200,85,1,4,0.4).total,-30)
near(scalp(200,85,1,4,0.4).be,88)
console.log(ng+' grid examples, '+nf+' scalp examples and both quote tables passed.')
