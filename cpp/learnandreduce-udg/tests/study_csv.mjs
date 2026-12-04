// Shared strict CSV reader/writer for experiment records. No external packages.
import fs from 'node:fs';
export function readCSV(path) {
  const text=fs.readFileSync(path,'utf8').replace(/^\uFEFF/,'');
  const rows=[];let row=[],field='',quoted=false;
  for(let i=0;i<text.length;i++) {
    const c=text[i];
    if(quoted) { if(c==='"') {if(text[i+1]==='"'){field+='"';i++;}else quoted=false;}else field+=c; }
    else if(c==='"')quoted=true;
    else if(c===','){row.push(field);field='';}
    else if(c==='\n'){row.push(field.replace(/\r$/,''));if(row.some(Boolean))rows.push(row);row=[];field='';}
    else field+=c;
  }
  if(quoted)throw Error(`Unclosed CSV quote: ${path}`);
  if(field||row.length){row.push(field.replace(/\r$/,''));rows.push(row);}
  const header=rows.shift()??[];
  return rows.map((r,i)=>{if(r.length!==header.length)throw Error(`CSV width mismatch ${path}:${i+2}`);return Object.fromEntries(header.map((h,j)=>[h,r[j]]));});
}
export function writeCSV(path,rows,header=Object.keys(rows[0]??{})) {
  const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';
  fs.writeFileSync(path,'\uFEFF'+[header,...rows.map(r=>header.map(h=>r[h]))].map(r=>r.map(quote).join(',')).join('\n')+'\n');
}
