// Re-read saved CSVs independently of the C++ in-memory checks.
import fs from 'node:fs';
import path from 'node:path';
import {readCSV,writeCSV} from './study_csv.mjs';
const root=path.resolve(process.argv[2]??'');
const results=readCSV(path.join(root,'data/results.csv'));
const answer=[];let failures=0;
const num=r=>Object.fromEntries(Object.entries(r).map(([k,v])=>[k,Number(v)]));
function need(ok,message){if(!ok)throw Error(message);}
for(const result of results) {
  const id=result.case_id,name=`case_${id}`,row={case_id:id,status:'ok',input_geometry_ok:0,kernel_geometry_ok:0,kernel_solution_ok:0,lifted_solution_ok:0,objective_ok:0,pair_topology_ok:0,rule_accounting_ok:0,error:''};
  try {
    need(result.status==='ok','Reduction case failed');
    const n=+result.n,k=+result.kernel_n,radius=+result.radius_scaled;
    const input=readCSV(path.join(root,'data/inputs',name+'.vertices.csv')).map(num);
    const inputEdges=readCSV(path.join(root,'data/inputs',name+'.edges.csv')).map(num);
    const kernel=readCSV(path.join(root,'data/kernels',name+'.vertices.csv')).map(num);
    const kernelEdges=readCSV(path.join(root,'data/kernels',name+'.edges.csv')).map(num);
    const ks=readCSV(path.join(root,'data/solutions',name+'.kernel.csv')).map(num);
    const full=readCSV(path.join(root,'data/solutions',name+'.lifted.csv')).map(num);
    need(input.length===n&&full.length===n&&kernel.length===k&&ks.length===k,'Vertex/solution count mismatch');
    need(inputEdges.length===+result.input_edges&&kernelEdges.length===+result.kernel_edges,'Edge count mismatch');
    const rules=readCSV(path.join(root,'data/rules',name+'.csv'));
    const safeNames=new Set(['neighborhood','degree_1','degree_2','simplicial_vertex','domination','single_edge','extended_single_edge','twin','extended_twin','clique_nbh_fast','unconfined','critical_set','heavy_set','heavy_set3','cut_vertex']);
    need(rules.length===15&&rules.every(r=>safeNames.has(r.rule)),'Unexpected enabled rule');
    need(rules.reduce((s,r)=>s+(+r.vertices_removed),0)===n-k,'Rule deletion accounting mismatch');row.rule_accounting_ok=1;
    const originalAdj=new Uint8Array(n*n),kernelAdj=new Uint8Array(k*k);
    input.forEach((v,i)=>need(v.vertex===i+1&&Number.isInteger(v.weight)&&v.weight>0,'Bad input vertex'));
    for(const e of inputEdges){need(e.source>=1&&e.source<e.target&&e.target<=n,'Bad input edge');need(!originalAdj[(e.source-1)*n+e.target-1],'Duplicate input edge');originalAdj[(e.source-1)*n+e.target-1]=1;}
    for(let u=0;u<n;u++)for(let v=u+1;v<n;v++) {
      const dx=input[u].x_scaled-input[v].x_scaled,dy=input[u].y_scaled-input[v].y_scaled;
      need(Boolean(originalAdj[u*n+v])===(dx*dx+dy*dy<=radius*radius),'Input geometry disagrees with edges');
    }row.input_geometry_ok=1;
    const mapped=new Set();
    kernel.forEach((v,i)=>{need(v.vertex===i+1&&v.original_vertex>=1&&v.original_vertex<=n&&!mapped.has(v.original_vertex),'Bad kernel mapping');mapped.add(v.original_vertex);const p=input[v.original_vertex-1];need(v.x_scaled===p.x_scaled&&v.y_scaled===p.y_scaled,'Coordinates changed');});
    for(const e of kernelEdges){need(e.source>=1&&e.source<e.target&&e.target<=k,'Bad kernel edge');need(!kernelAdj[(e.source-1)*k+e.target-1],'Duplicate kernel edge');kernelAdj[(e.source-1)*k+e.target-1]=1;}
    for(let u=0;u<k;u++)for(let v=u+1;v<k;v++) {
      const dx=kernel[u].x_scaled-kernel[v].x_scaled,dy=kernel[u].y_scaled-kernel[v].y_scaled;
      need(Boolean(kernelAdj[u*k+v])===(dx*dx+dy*dy<=radius*radius),'Kernel geometry mismatch');
    }row.kernel_geometry_ok=1;
    let kw=0,fw=0;
    ks.forEach((v,i)=>{need(v.vertex===i+1&&(v.selected===0||v.selected===1)&&v.weight===kernel[i].weight,'Bad kernel solution entry');kw+=v.selected*v.weight;});
    for(const e of kernelEdges)need(!(ks[e.source-1].selected&&ks[e.target-1].selected),'Kernel solution not independent');row.kernel_solution_ok=1;
    full.forEach((v,i)=>{need(v.vertex===i+1&&(v.selected===0||v.selected===1)&&v.weight===input[i].weight,'Bad lifted solution entry');fw+=v.selected*v.weight;});
    for(const e of inputEdges)need(!(full[e.source-1].selected&&full[e.target-1].selected),'Lifted solution not independent');row.lifted_solution_ok=1;
    need(fw===kw+(+result.offset)&&fw===+result.lifted_weight&&kw===+result.kernel_solution_weight,'Objective/offset relation mismatch');row.objective_ok=1;
    if(+id%2===1){const paired=readCSV(path.join(root,'data/inputs',`case_${+id-1}.vertices.csv`)).map(num);need(paired.length===n&&paired.every((v,i)=>v.x_scaled===input[i].x_scaled&&v.y_scaled===input[i].y_scaled),'Pair topology mismatch');}row.pair_topology_ok=1;
  }catch(error){row.status='failed';row.error=error.message;failures++;}
  answer.push(row);
}
writeCSV(path.join(root,'data/verification.csv'),answer);
console.log(`Independent saved-CSV verification: ${answer.length} cases, ${failures} failures`);
if(failures)process.exitCode=1;
