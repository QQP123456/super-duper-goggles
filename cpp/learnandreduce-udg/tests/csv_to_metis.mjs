// Interchange adapter: CSV remains the authoritative experiment data format.
import fs from 'node:fs';import {readCSV} from './study_csv.mjs';
const [verticesPath,edgesPath,output]=process.argv.slice(2);
if(!output)throw Error('Usage: node csv_to_metis.mjs vertices.csv edges.csv output.graph');
const vertices=readCSV(verticesPath),edges=readCSV(edgesPath),adj=vertices.map(()=>[]),seen=new Set();
vertices.forEach((v,i)=>{if(+v.vertex!==i+1||!Number.isInteger(+v.weight)||+v.weight<=0)throw Error('Invalid vertex or weight');});
for(const edge of edges){const u=+edge.source-1,v=+edge.target-1;if(!Number.isInteger(u)||!Number.isInteger(v)||u<0||v<0||u>=vertices.length||v>=vertices.length||u===v)throw Error('Invalid edge');const key=Math.min(u,v)+','+Math.max(u,v);if(seen.has(key))throw Error('Duplicate edge');seen.add(key);adj[u].push(v+1);adj[v].push(u+1);}
fs.writeFileSync(output,`${vertices.length} ${edges.length} 10\n`+vertices.map((v,i)=>[v.weight,...adj[i].sort((a,b)=>a-b)].join(' ')).join('\n')+(vertices.length?'\n':''));
console.log(`Wrote METIS interchange file: ${output}`);
