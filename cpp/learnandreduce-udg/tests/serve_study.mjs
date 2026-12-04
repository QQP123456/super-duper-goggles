// Local-only preview server. Files are restricted to the supplied experiments root.
import http from 'node:http';import fs from 'node:fs';import path from 'node:path';
const root=path.resolve(process.argv[2]);const port=Number(process.argv[3]??8765);
http.createServer((req,res)=>{
 try{const filename=path.resolve(root,'.'+decodeURIComponent(new URL(req.url,'http://localhost').pathname));
 if(!filename.startsWith(root+path.sep)){res.writeHead(403);res.end();return;}
 const type={'.html':'text/html; charset=utf-8','.csv':'text/csv; charset=utf-8','.md':'text/plain; charset=utf-8'}[path.extname(filename)]??'application/octet-stream';
 if(!fs.statSync(filename).isFile())throw Error('Not a file');res.writeHead(200,{'Content-Type':type});fs.createReadStream(filename).pipe(res);
 }catch{res.writeHead(404);res.end('Not found');}
}).listen(port,'127.0.0.1',()=>console.log(`Local report preview http://127.0.0.1:${port}`));
