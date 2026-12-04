import fs from 'node:fs';import {readCSV} from './study_csv.mjs';
const [input,output]=process.argv.slice(2);if(!output)throw Error('Usage: node solution_csv_to_vector.mjs solution.csv output.txt');
const rows=readCSV(input);rows.forEach((r,i)=>{if(+r.vertex!==i+1||!['0','1'].includes(r.selected))throw Error('Invalid solution CSV');});
fs.writeFileSync(output,rows.map(r=>r.selected).join('\n')+(rows.length?'\n':''));
