import {Workbook,SpreadsheetFile,FileBlob} from "@oai/artifact-tool";
import fs from "node:fs/promises";
import assert from "node:assert/strict";
const dir='../../outputs/raw_generalization_20261228';
const {headers,records,pairs,coverage}=JSON.parse(await fs.readFile('records.json','utf8'));
const font="Helvetica Neue",ink="#173249",teal="#086B68",fog="#EBF4F3",gray="#526A7A",blue="#E5EFF7",white="#FFFFFF",err="#96391E";
const wb=Workbook.create({defaultFont:font}),summary=wb.worksheets.add('核对总表'),docs=wb.worksheets.add('逐篇索引'),acts=wb.worksheets.add('异名活动对');
const get=(s,n)=>s.getRange(n);
const styleFont=(r,bold=false,color=ink,size=10)=>{r.format.font={name:font,size,color,bold}};
const num=(r,fmt='#,##0')=>{r.setNumberFormat(fmt);r.format.horizontalAlignment='right'};
const text=(s,x,t)=>{get(s,x).values=[[t]]};
const col=n=>{let c='';while(n){n--;c=String.fromCharCode(65+n%26)+c;n=Math.floor(n/26)}return c};
function recordsTable(s,labels,rs,widths,key){
 const end=rs.length+1,n=labels.length,last=col(n);
 assert.equal(widths.length,n);assert.ok(rs.every(r=>r.length===n));
 const rect=get(s,'A1:'+last+end);
 rect.values=[labels,...rs.map(r=>r.map(v=>typeof v==='string'&&v.startsWith('=')?"'"+v:v))];
 const t=s.tables.add('A1:'+last+end,true,key);t.showFilterButton=true;t.style='TableStyleLight1';
 const head=get(s,'A1:'+last+'1');
 styleFont(rect);rect.format.verticalAlignment='center';rect.format.rowHeight=19;
 rect.format.horizontalAlignment='left';
 head.format.fill=blue;head.format.rowHeight=29;head.format.horizontalAlignment='center';head.format.wrapText=true;styleFont(head,true);
 for(let j=0;j<n;j++)get(s,col(j+1)+'1').format.columnWidthPx=widths[j];
 s.freezePanes.freezeRows(1);s.freezePanes.freezeColumns(1);
}
recordsTable(docs,headers,records,[104,110,187,107,114,97,97,97,108,105,107,110,99,99,110,110,110,122,153,94,108,130,121,113,113,113,113,124,108,125,130,130,130,120,147,175],'SFTRecords');
num(get(docs,'F2:W716'));num(get(docs,'I2:I716'),'0.00%');num(get(docs,'X2:AJ716'),'0.00%');
get(docs,'S2:S716').format.horizontalAlignment="left";
get(docs,'E2:E716').conditionalFormats.addCustom('=OR(E2="解析失败",E2="结构无效")',{fill:'#FCE8DF',font:{bold:true,color:err}});
get(docs,'R2:R716').conditionalFormats.add("cellIs",{operator:'greaterThan',formula:0,format:{fill:'#FCE8DF',font:{color:err}}});
const headings=['样本 ID','分区','文体','人物','参考活动','SFT 候选','复核结果','NLI 判定','E3 常规','E2 严格','E8 补充','NLI 分数','E3 分差','E2 分差','E8 分差','票 A','票 B','理由 A','理由 B','活动对键'];
recordsTable(acts,headings,pairs,[106,112,185,164,332,332,109,110,105,102,105,141,134,134,134,79,79,256,256,259],'ActivityPairs');
num(get(acts,'L2:O842'),'0.00000000');get(acts,'D2:F842').format.wrapText=true;get(acts,'R2:S842').format.wrapText=true;
const estimate=(t,w)=>String(t||'').split(/\r?\n/).reduce((a,l)=>a+Math.max(1,Math.ceil([...l].reduce((n,c)=>n+(c.charCodeAt(0)>255?14:7.4),0)/w)),0);
pairs.forEach((r,j)=>{let n=Math.max(2,estimate(r[3],137),estimate(r[4],287),estimate(r[5],287),estimate(r[17],232),estimate(r[18],232));get(acts,'A'+(j+2)).format.rowHeight=15*n+6});
get(acts,'G2:G842').format.horizontalAlignment='center';
get(acts,'P2:Q842').format.horizontalAlignment='center';
get(acts,'G2:G842').conditionalFormats.addCustom('=OR(G2="D",G2="U")',{fill:'#FEF0D5',font:{color:'#804813'}});
for(const c of ['H','I','J','K'])get(acts,c+'2:'+c+'842').conditionalFormats.addCustom('=OR(AND($G2="N",'+c+'2="接受"),AND($G2="Y",'+c+'2="拒绝"))',{fill:'#FCE8DF',font:{color:err}});
summary.showGridLines=false;
let all=get(summary,'A1:K31');styleFont(all);all.format.rowHeight=18;all.format.verticalAlignment='center';
get(summary,'A1').format.columnWidth=2;
[198,83,88,88,110,98,95,94,110,101].forEach((w,j)=>get(summary,col(j+2)+'1').format.columnWidthPx=w);
get(summary,'B2:K2').format.borders={bottom:{style:'thin',color:'#9ACCC6'}};
text(summary,'B2','跨文体泛化实验原始结果');styleFont(get(summary,'B2'),true,ink,14);get(summary,'B2').format.rowHeight=26;
text(summary,'B3',summary.name);styleFont(get(summary,'B3'),false,gray);get(summary,'B4').format.rowHeight=7;
function section(n,t){
 text(summary,'B'+n,t);text(summary,'A'+n,'x');styleFont(get(summary,'A'+n),false,'#C1DDDA');
 const b=get(summary,'B'+n+':K'+n);styleFont(b,true,teal);b.format.fill=fog;b.format.rowHeight=21;b.format.borders={preset:'outside',style:'thin',color:'#DAEAE8'};
 get(summary,'B'+(n+1)).format.rowHeight=6;
}
function fields(n,name){
 const b=get(summary,'B'+n+':K'+n);b.values=[[name,'计划篇数','已评篇数','未评篇数','无效输出','命中数','预测数','参考数','整体 F1','异名对数']];
 b.format.fill=blue;styleFont(b,true);b.format.horizontalAlignment='center';b.format.rowHeight=21;
}
function entry(n,label,expected,dim){
 get(summary,'B'+n+':C'+n).values=[[label,expected]];
 const source=c=>"'逐篇索引'!$"+c+"$2:$"+c+"$716";
 const group=source(dim)+',$B'+n;
 const sumby=c=>'=SUMIFS('+source(c)+','+group+')';
 get(summary,'D'+n+':K'+n).formulas=[['=COUNTIF('+group+')','=C'+n+'-D'+n,'=COUNTIFS('+group+','+source('E')+',"解析失败")+COUNTIFS('+group+','+source('E')+',"结构无效")',sumby('F'),sumby('G'),sumby('H'),'=IF(H'+n+'+I'+n+'=0,"n.a.",2*G'+n+'/(H'+n+'+I'+n+'))',sumby('Q')]];
 num(get(summary,'C'+n+':K'+n));num(get(summary,'J'+n),'0.00%');
}
section(5,'按文体核对');fields(7,'文体');
coverage.forEach((r,i)=>entry(i+8,r.genre,Number(r.expected),'C'));
text(summary,'B16','全部文体');
get(summary,'C16:K16').formulas=[Array.from('CDEFGHIJK').map(c=>c==='J'?'=IF(H16+I16=0,"n.a.",2*G16/(H16+I16))':'=SUM('+c+'8:'+c+'15)')];
num(get(summary,'C16:K16'));num(get(summary,'J16'),'0.00%');styleFont(get(summary,'B16:K16'),true,teal);get(summary,'B16:K16').format.fill=fog;
section(18,'按分区核对');fields(20,'分区');
for (let [i,n,h] of [[21,'原测试','generalization'],[22,'公开补充','public'],[23,'受限补充','missing_references']])entry(i,n,coverage.reduce((a,v)=>a+Number(v[h]),0),'B');
for(const r of ['E8:E15','E21:E23'])get(summary,r).conditionalFormats.add('cellIs',{operator:'greaterThan',formula:0,format:{fill:'#FFEBDB',font:{color:err,bold:true}}});
section(25,'样本与字段');
const notes=['在逐篇索引里按样本 ID 或文体筛选。原预测行号对应所在分区的原文件，合并行号对应逐篇对照文件。两列均从 1 开始。','整体 F1 按合计命中数、预测数和参考数计算。未评篇目没有预测，汇总不计入分母。逐篇表保留原评测程序记录的空分母零值。','异名活动对中，Y 为接受，N 为拒绝，X 为错配，D 为两票分歧，U 为存疑。两次 AI 复核仅用 Y 和 N 评估改写。','E3 为常规、E2 为严格、E8 为补充实验。NLI 使用单向蕴含分数，Kev 使用接受与拒绝的分差。精确分数和阈值见逐对原表。','样本来自 RL-test 跨文体数据集。参考链为模型预标注，部分经复核。受限部分尚无可用的解压材料。'];
for(let i=0;i<notes.length;i++){text(summary,'B'+(27+i),notes[i]);styleFont(get(summary,'B'+(27+i)),false,gray);get(summary,'B'+(27+i)).format.rowHeight=20}
wb.recalculate();
const file=dir+'/泛化结果索引.xlsx';
await(await SpreadsheetFile.exportXlsx(wb)).save(file);
console.log('Exported',file);
const restored=await SpreadsheetFile.importXlsx(await FileBlob.load(file));
const sheets=restored.worksheets;
for(const [i,n]of ['核对总表','逐篇索引','异名活动对'].entries())assert.equal(sheets.getItemAt(i).name,n);
const head=sheets.getItemAt(0);
console.log((await restored.inspect({kind:'table',sheetId:head.name,range:'B15:K16',include:'values,formulas',tableMaxRows:2,tableMaxCols:10,maxChars:1200})).ndjson);
console.log((await restored.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:3},maxChars:400})).ndjson);
for(const [id,range]of [[0,'A1:K31'],[1,'A1:K9'],[2,'A1:K7']]){
 const image=await wb.render({sheetName:wb.worksheets.getItemAt(id).name,range,scale:1,format:'png'});
 await fs.writeFile('preview'+id+'.png',new Uint8Array(await image.arrayBuffer()));
}
const total=()=>head.getRange('C16:K16').values[0];
const req=[1050,715,335,15,3464,16459,17759,6928/34218,841];
console.log(total());assert.ok(total().every((x,i)=>Math.abs(x-req[i])<1e-11));
for(const [idx,raw]of [[1,records],[2,pairs]]){
 let s=sheets.getItemAt(idx);
 for(const n of [0,Math.floor(raw.length/2),raw.length-1])assert.equal(s.getCell(n+1,0).values[0][0],raw[n][0]);
}
const cell=sheets.getItemAt(1).getRange('F2'),v=cell.values[0][0];cell.values=[[0]];restored.recalculate();assert.equal(total()[4],3464-v);cell.values=[[v]];restored.recalculate();assert.equal(total()[4],3464);
console.log('Saved, reopened, verified formula inputs and record keys.');
