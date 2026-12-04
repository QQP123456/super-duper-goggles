// Exercise every report filter offline with a minimal DOM, without external packages.
import fs from 'node:fs';import vm from 'node:vm';
const html=fs.readFileSync(process.argv[2],'utf8');
const ids=new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]));
const nodes=new Map([...ids].map(id=>[id,{value:{cohort:'all',density:'all',measure:'reduced'}[id]??'',innerHTML:'',textContent:'',addEventListener(){}}]));
const document={getElementById(id){if(!nodes.has(id))throw Error(`Missing element: ${id}`);return nodes.get(id);}};
const script=html.match(/<script>([\s\S]*)<\/script>/)?.[1];if(!script)throw Error('No report script');
const context=vm.createContext({document,console});vm.runInContext(script,context,{timeout:3000});
let combinations=0;
for(const cohort of ['all','nonempty','stable_nonempty'])for(const density of ['all','4','8','16','32'])for(const measure of ['reduced','remaining']) {
 nodes.get('cohort').value=cohort;nodes.get('density').value=density;nodes.get('measure').value=measure;
 vm.runInContext('render()',context,{timeout:3000});
 for(const id of ['trend','empty','summary'])if(/NaN|undefined|Infinity/.test(nodes.get(id).innerHTML))throw Error(`Invalid rendered values: ${id}`);
 combinations++;
}
if(!nodes.get('coverage').innerHTML.includes('<tr>'))throw Error('Missing rule coverage table');
console.log(`PASS offline report script: ${combinations} filter combinations, all element IDs valid, no invalid chart values`);
