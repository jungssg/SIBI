import React, {useEffect,useMemo,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {LayoutDashboard, ClipboardList, Plus, ChevronRight, ChevronLeft, ArrowUpRight, ShieldCheck, FileText, Check, CarFront, MapPin, CalendarDays, CloudSun, CircleHelp, Sparkles, Search, Bell, Menu, X, Download, RotateCcw, Pencil, Info, AlertTriangle, Clock3, CheckCircle2, ArrowLeft, ClipboardCheck, Route, Eye, Copy, CircleDot, ExternalLink, LockKeyhole, KeyRound, Tv, BarChart3} from 'lucide-react';
import './style.css';

const STEPS=[{label:'사고 기본 정보',sub:'언제, 어디서 발생했나요?'},{label:'사고 당사자',sub:'양측 차량의 움직임'},{label:'충돌 상세',sub:'어떻게 사고가 났나요?'},{label:'검토 및 제출',sub:'입력 내용을 확인하세요'}];
const initial={date:'',time:'',roadType:'',weather:'',location:'',accidentType:'',aDirection:'',bDirection:'',aSignal:'',bSignal:'',aSpeed:'',bSpeed:'',collision:'',impactA:'',impactB:'',description:'',dashcam:'',evidence:''};
const examples={date:'2026-12-12',time:'14:30',roadType:'신호 교차로',weather:'맑음',location:'서울특별시 내 교차로',accidentType:'자동차 대 자동차',aDirection:'직진',bDirection:'좌회전',aSignal:'녹색',bSignal:'비보호 좌회전',aSpeed:'40',bSpeed:'모름',collision:'교차로 내 충돌',impactA:'차량 앞부분',impactB:'차량 측면',description:'신호등과 비보호 좌회전 표지가 있는 교차로에서 녹색 신호에 직진 중이던 제 차량(A)과 맞은편에서 비보호 좌회전하던 상대 차량(B)이 충돌했습니다. 상대 차량이 좌회전을 시작한 시점과 정확한 속도는 알 수 없습니다.',dashcam:'있음',evidence:'전방 블랙박스 영상 보유'};
const fieldNames={date:'사고 날짜',time:'사고 시간',roadType:'도로 환경',weather:'날씨',location:'사고 위치',accidentType:'사고 당사자 유형',aDirection:'A 차량 진행 방향',bDirection:'B 차량 진행 방향',aSignal:'A 차량 신호',bSignal:'B 차량 신호',aSpeed:'A 차량 속도(km/h)',bSpeed:'B 차량 속도(km/h)',collision:'사고 상황',impactA:'A 차량 충돌 부위',impactB:'B 차량 충돌 부위',description:'사고 경황',dashcam:'블랙박스 여부',evidence:'추가 증거'};
const requiredByStep=[['date','roadType','accidentType'],['aDirection','bDirection','aSignal','bSignal'],['collision','description'],[]];
const encoder=new TextEncoder();
function toHex(bytes){return Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('')}
async function hashPassword(password,salt){const key=await crypto.subtle.importKey('raw',encoder.encode(password),'PBKDF2',false,['deriveBits']);const bits=await crypto.subtle.deriveBits({name:'PBKDF2',salt:Uint8Array.from(salt.match(/.{2}/g).map(x=>parseInt(x,16))),iterations:150000,hash:'SHA-256'},key,256);return toHex(new Uint8Array(bits))}
const createSalt=()=>toHex(crypto.getRandomValues(new Uint8Array(16)));
const demoReport={title:'신호 교차로 직진·비보호 좌회전 사고',summary:'녹색 신호 직진 차량 A와 비보호 좌회전 차량 B의 교차로 내 충돌 상황을 가정한 예시입니다.',faultA:20,faultB:80};
const statuses={RECEIVED:['분석 대기','waiting'],ANALYZING:['분석 진행중','progress'],NEEDS_INFO:['정보 보완 필요','warning'],NEEDS_REVIEW:['추가 검토 필요','warning'],COMPLETED:['분석 완료','complete'],ERROR:['오류 발생','danger']};
const formatDate=(d)=>d?new Date(`${d}T00:00:00`).toLocaleDateString('ko-KR',{year:'numeric',month:'2-digit',day:'2-digit'}):'-';
function loadCases(){try{return JSON.parse(localStorage.getItem('sibi_cases_v1')||'[]')}catch{return []}}
function Field({label,required,help,children,error}){return <label className="field"><span className="field-label">{label}{required&&<span className="required"> *</span>}{help&&<span className="help" title={help}><CircleHelp size={14}/></span>}</span>{children}{error&&<span className="error-msg"><AlertTriangle size={13}/> {error}</span>}</label>}
function Select({value,onChange,options,placeholder='선택해주세요'}){return <select value={value} onChange={e=>onChange(e.target.value)}><option value="">{placeholder}</option>{options.map(o=><option key={o} value={o}>{o}</option>)}</select>}
function PillRadio({value,onChange,options}){return <div className="pill-group">{options.map(o=><button key={o} type="button" className={`pill ${value===o?'active':''}`} onClick={()=>onChange(o)}>{o}</button>)}</div>}

function App(){
 const [page,setPage]=useState('dashboard');const [receiptCase,setReceiptCase]=useState(null);const [submitting,setSubmitting]=useState(false);const [serverCase,setServerCase]=useState(null);const [password,setPassword]=useState('');const [passwordConfirm,setPasswordConfirm]=useState('');const [lookupNumber,setLookupNumber]=useState('');const [lookupPassword,setLookupPassword]=useState('');const [lookupBusy,setLookupBusy]=useState(false);const [authorized,setAuthorized]=useState(null);const [cases,setCases]=useState(loadCases);const [step,setStep]=useState(0);const [form,setForm]=useState({...initial});const [errors,setErrors]=useState({});const [selected,setSelected]=useState(null);const [editing,setEditing]=useState(null);const [sidebar,setSidebar]=useState(false);const [toast,setToast]=useState('');
 useEffect(()=>
  localStorage.setItem(
    'sibi_cases_v1',
    JSON.stringify(cases)
  ),
  [cases]);
 useEffect(()=>{if(toast){let t=setTimeout(()=>setToast(''),3500);return()=>clearTimeout(t)}},[toast]);
 const set=(name,v)=>{setForm(f=>({...f,[name]:v}));setErrors(e=>({...e,[name]:''}))};
 const startNew=()=>{setServerCase(null);setReceiptCase(null);setPassword('');setPasswordConfirm('');setAuthorized(null);setForm({...initial});setEditing(null);setStep(0);setErrors({});setPage('create');setSidebar(false)};
 const editCase=c=>{setPassword('');setPasswordConfirm('');setForm({...initial,...c.form});setEditing(c.id);setSelected(c.id);setStep(0);setErrors({});setPage('create');setSidebar(false)};
 const go=(p)=>{setPage(p);setSidebar(false)};
 const validate=(n)=>{let obj={};requiredByStep[n].forEach(key=>{if(!String(form[key]||'').trim())obj[key]='필수 입력 항목입니다. 알 수 없는 경우 모름을 선택하세요.'});if(n===2&&form.description.trim()&&form.description.trim().length<20)obj.description='사고 경황을 20자 이상 입력해주세요.';setErrors(obj);return Object.keys(obj).length===0};
 const next=()=>{if(validate(step)){setStep(v=>Math.min(3,v+1));window.scrollTo({top:0,behavior:'smooth'})}};

 const submit=async()=>{
    if(submitting)return;
    for(let i=0;i<3;i++){
      if(!validate(i)){setStep(i);setToast('필수 입력 항목을 확인해주세요.');return;}
    }
    if(!editing&&(password.length<8||password.length>128||password!==passwordConfirm)){
      setToast('조회 비밀번호는 8~128자로 설정하고 확인값과 일치시켜주세요.');return;
    }

    // 이전 버전에서 브라우저에 저장한 사건 수정은 기존 테스트 방식으로 유지한다.
    // 서버 사건 수정은 인증 API 구현 후 연결할 예정.
    if(editing){
      if(authorized!==editing){setToast('조회 인증 후 수정할 수 있습니다.');return;}
      const old=cases.find(c=>c.id===editing);
      if(!old){setToast('수정할 테스트 사건을 찾지 못했습니다.');return;}
      const record={...old,form:{...form},version:(old.version||0)+1,status:'RECEIVED',updatedAt:new Date().toISOString()};
      setCases(prev=>[record,...prev.filter(c=>c.id!==editing)]);
      setSelected(editing);setReceiptCase(null);setPage('detail');
      setToast('브라우저 테스트 사건의 수정 내용이 저장되었습니다.');
      return;
    }

    setSubmitting(true);
    try{
      // 신규 사건은 브라우저가 아닌 FastAPI가 사건번호를 발급하고 DB에 저장한다.
      const response=await fetch('http://localhost:8000/api/v1/cases',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({form:{...form},password})
      });
      if(!response.ok){
        if(response.status===422)throw new Error('입력값이 서버 검증을 통과하지 못했습니다. (422)');
        throw new Error(`사건 등록 실패 (HTTP ${response.status})`);
      }
      const result=await response.json();
      if(!result.case_number)throw new Error('서버 응답에 사건번호가 없습니다.');
      setReceiptCase({id:result.case_number,caseId:result.case_id,status:result.status,version:result.input_version});
      setPassword('');setPasswordConfirm('');
      setAuthorized(null);setSelected(null);setServerCase(null);
      setPage('receipt');
      setToast('서버에 사건이 등록되었습니다. 사건번호와 비밀번호를 보관해 주세요.');
    }catch(error){
      console.error('사건 등록 API 오류:',error);
      setToast(error.message||'서버 통신에 실패했습니다.');
    }finally{
      setSubmitting(false);
    }
  };
 const lookup=async(e)=>{
    e.preventDefault();
    if(lookupBusy)return;
    setLookupBusy(true);
    setServerCase(null);
    setAuthorized(null);
    setSelected(null);
    try{
      const response=await fetch('http://localhost:8000/api/v1/cases/lookup',{
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({
          case_number:lookupNumber.trim().toUpperCase(),
          password:lookupPassword
        })
      });
      if(!response.ok){
        if(response.status===401)throw new Error('사건번호 또는 비밀번호가 일치하지 않습니다.');
        if(response.status===429)throw new Error('조회 시도 횟수를 초과했습니다. 15분 후 다시 시도해주세요.');
        if(response.status===422)throw new Error('사건번호와 비밀번호 입력값을 확인해 주세요.');
        throw new Error(`사건 조회 중 서버 오류가 발생했습니다. (HTTP ${response.status})`);
      }
      const result=await response.json();
      if(!result.success||!result.case?.case_number||!result.case?.accident_data){
        throw new Error('서버 응답에 사건 정보가 없습니다.');
      }
      const saved=result.case;
      const record={
        id:saved.case_number,
        caseId:saved.id,
        form:{...initial,...saved.accident_data},
        version:saved.input_version,
        status:saved.status,
        createdAt:saved.created_at,
        updatedAt:saved.updated_at,
        source:'server'
      };
      setServerCase(record);
      setAuthorized(record.id);
      setSelected(record.id);
      setLookupPassword('');
      setPage('detail');
      setToast('Supabase에 저장된 사건을 조회했습니다.');
    }catch(error){
      console.error('사건 조회 API 오류:',error);
      setToast(error.message||'사건 조회에 실패했습니다.');
    }finally{
      setLookupBusy(false);
    }
  };
 const current=authorized===selected&&serverCase?.id===selected?serverCase:null;
 const receipt=receiptCase;
 const nav=[{key:'dashboard',label:'대시보드',icon:LayoutDashboard},{key:'cases',label:'사건 조회',icon:ClipboardList},{key:'create',label:'새 사고 등록',icon:Plus}];
 const openLookup=(id='')=>{setLookupNumber(id);setLookupPassword('');setAuthorized(null);setSelected(null);setServerCase(null);setReceiptCase(null);go('cases')};
 const copyCaseNumber=async(id)=>{try{await navigator.clipboard.writeText(id);setToast('사건번호를 복사했습니다.')}catch{setToast('복사할 수 없습니다. 사건번호를 직접 선택해 복사해 주세요.')}};
 return <div className="app">
  <aside className={`sidebar ${sidebar?'open':''}`}><div className="brand"><div className="brand-mark"><Route size={22} strokeWidth={2.5}/></div><div><strong>SIBI<span className="brand-dot">.</span></strong><small>사고 분석의 새로운 기준</small></div></div><div className="sidebar-label">WORKSPACE</div><nav>{nav.map(item=>{let Icon=item.icon;return <button key={item.key} className={`nav-item ${page===item.key?'selected':''}`} onClick={()=>item.key==='create'?startNew():go(item.key)}><Icon size={19}/>{item.label}</button>})}</nav><div className="side-spacer"/><div className="side-info"><div className="side-info-icon"><ShieldCheck size={19}/></div><strong>신뢰할 수 있는 사고 분석</strong><p>공식 과실비율 인정기준과 한문철TV 유사 사례를 함께 참고하는 AI 분석 서비스입니다.</p><span>AI 분석 기능 연결 예정 <ArrowUpRight size={13}/></span></div><div className="side-foot"><div className="avatar">S</div><div><strong>SIBI Workspace</strong><small>Prototype · v0.3</small></div><div className="side-more">•••</div></div></aside>
  {sidebar&&<button className="overlay" onClick={()=>setSidebar(false)} aria-label="메뉴 닫기"/>}
  <div className="main"><header className="topbar"><button className="hamburger" onClick={()=>setSidebar(true)}><Menu size={22}/></button><div className="crumb">SIBI <ChevronRight size={14}/> <strong>{page==='dashboard'?'대시보드':page==='cases'?'사건 조회':page==='create'?'새 사고 등록':page==='receipt'?'접수 완료':'사건 상세'}</strong></div>  <div className="top-actions"><span className="test-badge"><CircleDot size={12}/> 서버 등록 연동 테스트</span><button className="icon-button" onClick={()=>setToast('알림 기능은 백엔드 연결 후 제공됩니다.')} aria-label="알림"><Bell size={19}/></button><div className="small-avatar">S</div></div></header>
  <main className="content">
  {page==='dashboard'&&<><section className="welcome"><div><div className="eyebrow"><span className="eyebrow-line"/> SMART ACCIDENT ANALYSIS</div><h1>사고 이후의 막막함,<br/><em>명확한 분석</em>으로 바꾸세요.</h1><p>사고 상황을 바탕으로 공식 과실비율 인정기준과 한문철TV의 유사 사고 사례를 함께 비교해 판단 근거를 제시합니다.</p><button className="primary-button hero-button" onClick={startNew}>새 사고 분석 시작하기 <ArrowUpRight size={17}/></button></div><div className="hero-graphic"><div className="hero-grid"/><div className="hero-circle circle1"/><div className="hero-circle circle2"/><div className="hero-road road-a"/><div className="hero-road road-b"/><div className="hero-car car-a"><CarFront size={33}/></div><div className="hero-car car-b"><CarFront size={33}/></div><div className="hero-float"><Sparkles size={14}/> AI 사고 분석</div></div></section>
    <div className="section-heading"><div><h2>전체 사건 현황</h2><p>SIBI 서비스 전체의 사고 처리 실적입니다. 실제 운영 API 연결 후 표시됩니다.</p></div><span className="data-pending"><CircleDot size={13}/> 서버 통계 연동 전</span></div>
    <div className="stats"><div className="stat-card"><span className="stat-icon blue"><ClipboardList size={21}/></span><div><p>전체 접수 사건</p><strong>— <span>건</span></strong></div></div><div className="stat-card"><span className="stat-icon amber"><Clock3 size={21}/></span><div><p>진행 중인 사건</p><strong>— <span>건</span></strong></div></div><div className="stat-card"><span className="stat-icon mint"><CheckCircle2 size={21}/></span><div><p>분석 완료 사건</p><strong>— <span>건</span></strong></div></div></div>
    <div className="dashboard-grid"><section className="surface recent"><div className="surface-head"><div><h3>두 가지 근거를 함께 확인하는 AI 분석</h3><span>공식 인정기준 + 한문철TV 유사 사고 사례</span></div></div><div className="evidence-preview"><div className="evidence-row"><span className="evidence-symbol official"><FileText size={21}/></span><div><strong>공식 과실비율 인정기준</strong><p>기본 과실비율 · 수정요소 · 관련 법규를 근거로 검토</p></div></div><div className="evidence-row"><span className="evidence-symbol video"><Tv size={21}/></span><div><strong>한문철TV 유사 사례 검색</strong><p>유사 충돌 상황과 판단 의견을 비교해 보조 근거 제공 <span className="soon">연동 예정</span></p></div></div><div className="evidence-caution"><Info size={15}/> 영상 의견은 공식 인정기준과 구별해서 표시하며, 실제 과실비율을 확정하지 않습니다.</div></div></section><section className="surface how"><div className="surface-head"><div><h3>이용 가이드</h3><span>로그인 없이 사고를 등록하고 조회할 수 있어요</span></div></div><div className="guide-step"><div className="guide-n">01</div><div><strong>사고 정보 · 조회 비밀번호 설정</strong><p>사고 상황을 입력하고 조회에 사용할 비밀번호를 직접 정합니다.</p></div></div><div className="guide-step"><div className="guide-n">02</div><div><strong>공식 기준 및 유사 사례 분석</strong><p>AI가 근거를 비교해 보고서를 작성합니다. <span className="soon">연동 예정</span></p></div></div><div className="guide-step"><div className="guide-n">03</div><div><strong>사건번호 + 비밀번호로 조회</strong><p>담당자 검토 후 등록한 사건의 분석 결과를 확인합니다.</p></div></div></section></div></>}
  {page==='cases'&&<><div className="page-title-row"><div><div className="eyebrow light">CASE LOOKUP</div><h1>사건 조회</h1><p>사건번호와 등록할 때 설정한 비밀번호로 본인의 사건을 조회하세요.</p></div><button className="primary-button" onClick={startNew}><Plus size={17}/> 새 사건 등록</button></div><div className="lookup-layout"><section className="surface lookup-card"><div className="lookup-header"><span className="lookup-icon"><LockKeyhole size={24}/></span><div><h3>내 사건 찾기</h3><p>사건번호와 조회 비밀번호를 입력하세요.</p></div></div><form onSubmit={lookup} className="lookup-form"><Field label="사건번호" required><input autoComplete="off" value={lookupNumber} onChange={e=>setLookupNumber(e.target.value)} placeholder="예: SIBI-2026-XXXXX" required/></Field><Field label="조회 비밀번호" required><input type="password" autoComplete="off" value={lookupPassword} onChange={e=>setLookupPassword(e.target.value)} placeholder="사건 등록 시 설정한 비밀번호" required/></Field><button type="submit" disabled={lookupBusy} className="primary-button lookup-button"><Search size={17}/>{lookupBusy?'확인 중...':'사건 조회하기'}</button></form><div className="lookup-note"><ShieldCheck size={16}/> 사건번호와 비밀번호는 FastAPI에서 검증하며, 인증된 사건 정보만 표시합니다. 10회 인증 실패 시 15분간 조회가 제한됩니다.</div></section><section className="surface example-card"><div className="surface-head"><div><h3>분석 결과 예시</h3><span>서비스 화면 미리보기 · 실제 사건이 아닙니다</span></div><span className="demo-pill">DEMO</span></div><div className="example-content"><h3>{demoReport.title}</h3><p>{demoReport.summary}</p><div className="fault-comparison"><div className="fault-party-a"><span>내 차량 A</span><strong>{demoReport.faultA}%</strong></div><div className="fault-meter"><span style={{width:`${demoReport.faultA}%`}}/><span style={{width:`${demoReport.faultB}%`}}/></div><div className="fault-party-b"><span>상대 차량 B</span><strong>{demoReport.faultB}%</strong></div></div><div className="mini-evidence"><FileText size={17}/><div><strong>공식 인정기준</strong><p>해당 사고유형의 기본 과실비율과 수정요소를 검토하는 영역입니다.</p></div></div><div className="mini-evidence"><Tv size={17}/><div><strong>한문철TV 유사 사례</strong><p>유사 영상, 사건 쟁점, 판단 의견 및 출처를 제공할 예정입니다. (현재 실제 검색 결과 없음)</p></div></div><div className="example-disclaimer"><AlertTriangle size={16}/> 과실비율은 화면 설명용 가상 수치이며 실제 공식 기준 적용 결과가 아닙니다.</div></div></section></div></>}
  {page==='create'&&<><div className="page-title-row form-title"><div><div className="eyebrow light">NEW ACCIDENT REPORT</div><h1>{editing?'사고 정보 수정':'새 사고 등록'}</h1><p>정확한 분석을 위해 기억나는 사실을 최대한 구체적으로 입력해 주세요.</p></div><button className="subtle-back" onClick={()=>go(editing?'detail':'dashboard')}><ArrowLeft size={17}/> 돌아가기</button></div><div className="wizard-layout"><aside className="step-panel"><div className="steps-title">진행 단계 <span>{step+1} / 4</span></div><div className="progress-bar"><div style={{width:`${(step+1)*25}%`}}/></div><div className="step-links">{STEPS.map((s,i)=><button key={s.label} className={`step-link ${step===i?'current':''} ${i<step?'done':''}`} onClick={()=>{if(i<step){setStep(i);setErrors({})}}}><span className="step-number">{i<step?<Check size={16}/>:String(i+1).padStart(2,'0')}</span><span><strong>{s.label}</strong><small>{s.sub}</small></span></button>)}</div><div className="privacy-note"><ShieldCheck size={19}/><p>개인정보 보호 안내<br/><span>성명, 연락처, 차량번호 등의 개인정보는 입력하지 마세요.</span></p></div></aside>
  <div className="wizard-main"><section className="surface form-surface"><div className="form-head"><div className="step-label">STEP {String(step+1).padStart(2,'0')} <span>/ 04</span></div><h2>{STEPS[step].label}</h2><p>{['사고가 발생한 기본적인 상황을 알려주세요.','사고 당시 내 차량과 상대 차량의 움직임을 알려주세요.','충돌 당시 상황을 가능한 한 구체적으로 설명해 주세요.','입력한 정보가 맞는지 확인한 뒤 제출해 주세요.'][step]}</p></div>
   {step===0&&<div className="form-body"><div className="section-caption"><CalendarDays size={17}/> 사고 발생 정보</div><div className="field-grid"><Field label="사고 날짜" required error={errors.date}><input type="date" value={form.date} onChange={e=>set('date',e.target.value)}/></Field><Field label="사고 시간"><input type="time" value={form.time} onChange={e=>set('time',e.target.value)}/></Field><Field label="도로 환경" required error={errors.roadType}><Select value={form.roadType} onChange={v=>set('roadType',v)} options={['신호 교차로','비신호 교차로','회전교차로','일반 직선도로','이면도로 / 골목길','주차장','고속도로','횡단보도 인근','기타','모름']}/></Field><Field label="날씨"><Select value={form.weather} onChange={v=>set('weather',v)} options={['맑음','흐림','비','눈','안개','모름']}/></Field></div><Field label="사고 위치" help="정확한 집 주소나 개인정보를 적지 않아도 됩니다."><div className="input-icon"><MapPin size={17}/><input value={form.location} onChange={e=>set('location',e.target.value)} placeholder="예: 서울시 ○○구 교차로 (선택)"/></div></Field><div className="divider-line"/><div className="section-caption"><CarFront size={18}/> 사고 당사자 유형</div><Field label="어떤 유형의 사고였나요?" required error={errors.accidentType}><div className="type-grid">{['자동차 대 자동차','자동차 대 보행자','자동차 대 자전거','자동차 대 이륜차'].map(t=><button type="button" key={t} className={`type-card ${form.accidentType===t?'active':''}`} onClick={()=>set('accidentType',t)}><CarFront size={20}/><span>{t}</span><span className="type-check">{form.accidentType===t&&<Check size={12}/>}</span></button>)}</div></Field></div>}
   {step===1&&<div className="form-body"><div className="party-card a-party"><div className="party-head"><span className="party-label a-label">A</span><div><strong>내 차량 (사용자 A)</strong><p>사고 당시 나의 운전 상황</p></div></div><div className="field-grid"><Field label="진행 방향" required error={errors.aDirection}><Select value={form.aDirection} onChange={v=>set('aDirection',v)} options={['직진','좌회전','우회전','유턴','차로 변경','후진','정차','주차 중','횡단','모름']}/></Field><Field label="신호 상태" required error={errors.aSignal}><Select value={form.aSignal} onChange={v=>set('aSignal',v)} options={['녹색','황색','적색','녹색 화살표','비보호 좌회전','신호등 없음','모름']}/></Field></div><Field label="사고 당시 속도 (km/h)" help="정확하지 않다면 비워두거나 모름을 입력해도 됩니다."><input value={form.aSpeed} onChange={e=>set('aSpeed',e.target.value)} placeholder="예: 40 또는 모름"/></Field></div><div className="party-card b-party"><div className="party-head"><span className="party-label b-label">B</span><div><strong>상대 차량 (상대방 B)</strong><p>확인할 수 있는 상대방의 운전 상황</p></div></div><div className="field-grid"><Field label="진행 방향" required error={errors.bDirection}><Select value={form.bDirection} onChange={v=>set('bDirection',v)} options={['직진','좌회전','우회전','유턴','차로 변경','후진','정차','주차 중','횡단','모름']}/></Field><Field label="신호 상태" required error={errors.bSignal}><Select value={form.bSignal} onChange={v=>set('bSignal',v)} options={['녹색','황색','적색','녹색 화살표','비보호 좌회전','신호등 없음','모름']}/></Field></div><Field label="사고 당시 속도 (km/h)"><input value={form.bSpeed} onChange={e=>set('bSpeed',e.target.value)} placeholder="예: 30 또는 모름"/></Field></div><div className="hint"><Info size={18}/> 상대방의 신호나 속도를 모른다면 추측하지 말고 <b>모름</b>을 선택하세요.</div></div>}
   {step===2&&<div className="form-body"><div className="section-caption"><Route size={18}/> 충돌 정보</div><Field label="사고 상황" required error={errors.collision}><Select value={form.collision} onChange={v=>set('collision',v)} options={['교차로 내 충돌','차로 변경 중 충돌','후방 추돌','정면 충돌','측면 충돌','주차 / 후진 중 충돌','횡단 중 충돌','기타','모름']}/></Field><div className="field-grid"><Field label="내 차량 (A) 충돌 부위"><Select value={form.impactA} onChange={v=>set('impactA',v)} options={['차량 앞부분','차량 뒷부분','차량 좌측면','차량 우측면','모름']}/></Field><Field label="상대 차량 (B) 충돌 부위"><Select value={form.impactB} onChange={v=>set('impactB',v)} options={['차량 앞부분','차량 뒷부분','차량 좌측면','차량 우측면','모름']}/></Field></div><div className="divider-line"/><div className="section-caption"><FileText size={18}/> 사고 경황</div><Field label="어떤 사고였는지 자세히 설명해 주세요" required error={errors.description}><textarea rows={6} value={form.description} onChange={e=>set('description',e.target.value)} placeholder="예: 저는 녹색 신호에 직진 중이었고, 반대편에서 비보호 좌회전하던 차량과 교차로 중앙에서 충돌했습니다. 사고 당시 상대 차량의 속도는 정확히 알지 못합니다."/><div className="input-meta"><span>사실과 추측을 구분해 작성해 주세요.</span><span>{form.description.length}자</span></div></Field><div className="divider-line"/><Field label="블랙박스 영상이 있나요?"><PillRadio value={form.dashcam} onChange={v=>set('dashcam',v)} options={['있음','없음','모름']}/></Field><Field label="기타 증거 / 참고사항"><textarea rows={3} value={form.evidence} onChange={e=>set('evidence',e.target.value)} placeholder="예: 블랙박스 보유, 목격자 있음, 도로 표지판 등 (선택)"/></Field></div>}
   {step===3&&<div className="form-body"><div className="review-intro"><ClipboardCheck size={22}/><div><strong>입력 내용 최종 확인</strong><p>제출 후에도 같은 사건에서 정보를 수정할 수 있습니다.</p></div></div>{[['기본 정보',[['사고 날짜',formatDate(form.date)],['사고 시간',form.time||'미입력'],['도로 환경',form.roadType],['날씨',form.weather||'미입력'],['사고 위치',form.location||'미입력'],['사고 유형',form.accidentType]]],['차량 상황',[['A 진행 방향',form.aDirection],['A 신호',form.aSignal],['A 속도',form.aSpeed||'미입력'],['B 진행 방향',form.bDirection],['B 신호',form.bSignal],['B 속도',form.bSpeed||'미입력']]],['사고 상세',[['충돌 상황',form.collision],['A 충돌 부위',form.impactA||'미입력'],['B 충돌 부위',form.impactB||'미입력'],['블랙박스',form.dashcam||'미입력']]]].map(([title,rows],i)=><div className="review-section" key={title}><div className="review-header"><strong>{title}</strong><button onClick={()=>setStep(i)}><Pencil size={13}/> 수정</button></div><div className="review-grid">{rows.map(([k,v])=><div key={k}><span>{k}</span><strong>{v||'미입력'}</strong></div>)}</div></div>)}<div className="review-section"><div className="review-header"><strong>사고 경황</strong><button onClick={()=>setStep(2)}><Pencil size={13}/> 수정</button></div><p className="description-review">{form.description}</p></div>{!editing&&<div className="password-panel"><div className="section-caption"><KeyRound size={18}/> 사건 조회용 비밀번호 설정</div><p>등록 후 사건번호와 이 비밀번호로 조회합니다. 8자 이상으로 설정하세요. 비밀번호를 분실하면 현재 테스트 버전에서는 복구할 수 없습니다.</p><div className="field-grid"><Field label="조회 비밀번호" required><input type="password" autoComplete="new-password" minLength={8} value={password} onChange={e=>setPassword(e.target.value)} placeholder="8자 이상 입력"/></Field><Field label="비밀번호 확인" required><input type="password" autoComplete="new-password" minLength={8} value={passwordConfirm} onChange={e=>setPasswordConfirm(e.target.value)} placeholder="동일한 비밀번호 재입력"/></Field></div>{passwordConfirm&&password!==passwordConfirm&&<span className="error-msg"><AlertTriangle size={13}/> 비밀번호가 일치하지 않습니다.</span>}</div>}{editing&&<div className="hint"><LockKeyhole size={18}/> 이미 설정한 조회 비밀번호가 유지됩니다.</div>}<div className="hint"><Info size={18}/><span>{editing?'이전 브라우저 테스트 사건은 로컬에 수정 저장됩니다.':'제출하면 FastAPI를 통해 Supabase에 실제 사건이 저장됩니다. AI 분석은 아직 실행되지 않습니다.'}</span></div></div>}
   <div className="form-footer"><button className="secondary-button" onClick={()=>{if(step===0)go(editing?'detail':'dashboard');else {setStep(step-1);setErrors({})}}}><ChevronLeft size={17}/>{step===0?'취소':'이전 단계'}</button><div className="footer-right">
<button className="ghost-button" onClick={()=>{setForm({...examples});setErrors({});setToast('예시 사고 데이터를 채웠습니다.')}}><Sparkles size={15}/> 예시 채우기</button>{step<3?<button className="primary-button" onClick={next}>다음 단계 <ChevronRight size={17}/></button>:<button className="primary-button" onClick={submit} disabled={submitting}><Check size={17}/>{submitting?'서버에 등록 중...':editing?'수정 내용 저장 (모의)':'비밀번호 설정 후 사건 등록'}</button>}</div></div></section><div className="bottom-note"><ShieldCheck size={17}/> SIBI의 분석 결과는 참고용이며 법적 효력이 없습니다.</div></div></div></>}
  {page==='receipt'&&receipt&&<div className="receipt-page"><section className="surface receipt-card"><div className="receipt-success-icon"><CheckCircle2 size={37}/></div><div className="eyebrow light">CASE REGISTERED</div><h1>사고 접수가 완료되었습니다</h1><p className="receipt-subtitle">사건이 Supabase에 저장되었습니다. 나중에 결과를 확인하려면 사건번호와 등록 시 설정한 비밀번호가 필요합니다.</p><div className="receipt-number-wrap"><div className="receipt-label">내 사건번호</div><div className="receipt-number-row"><strong className="receipt-number">{receipt.id}</strong><button className="secondary-button" onClick={()=>copyCaseNumber(receipt.id)}><Copy size={16}/> 사건번호 복사</button></div><p>이 사건번호를 안전한 곳에 기록해 주세요.</p></div><div className="receipt-secret"><LockKeyhole size={24}/><div><strong>조회 비밀번호는 등록할 때 설정한 비밀번호입니다.</strong><p>보안을 위해 비밀번호를 다시 표시하지 않습니다. 사건번호와 비밀번호를 모두 보관해 주세요.</p></div></div><div className="receipt-warning"><ShieldCheck size={20}/><div><strong>조회 정보 보관 안내</strong><p>로그인 없는 서비스입니다. 사건번호 또는 비밀번호를 잃어버리면 조회가 어려울 수 있습니다. 공용 PC에서 보관하지 마세요.</p></div></div><div className="receipt-actions"><button className="secondary-button" onClick={()=>go('dashboard')}><ArrowLeft size={17}/> 홈으로</button><button className="primary-button" onClick={()=>openLookup(receipt.id)}>사건 조회하러 가기 <ChevronRight size={17}/></button></div><p className="receipt-test-note"><Info size={15}/> 이 사건은 FastAPI를 통해 Supabase에 저장됐습니다. 사건 조회 인증은 FastAPI와 연결되어 있습니다. AI 분석과 사고 정보 수정은 아직 서버에 연결되지 않았습니다. 사건번호와 비밀번호를 안전하게 보관하세요.</p></section></div>}
  {page==='detail'&&current&&<><div className="detail-top"><button className="subtle-back" onClick={()=>openLookup()}><ArrowLeft size={17}/> 사건 조회로</button><span className="status waiting"><Clock3 size={13}/> {statuses[current.status]?.[0]||current.status}</span></div><div className="page-title-row"><div><div className="eyebrow light">ACCIDENT CASE</div><h1>{current.form.roadType} 사고</h1><p>{current.id} · 사고일 {formatDate(current.form.date)} · 입력 버전 {current.version}</p></div><div className="detail-buttons"><button className="secondary-button" disabled title="서버 사고 정보 수정 기능은 추후 구현합니다."><Pencil size={16}/> 정보 수정 (준비 중)</button></div></div><div className="detail-layout"><div className="surface detail-main"><div className="surface-head"><div><h3>사고 입력 정보</h3><span>현재 버전의 사고 상세 내역</span></div></div><div className="detail-field-list">{Object.entries(fieldNames).map(([k,label])=><div className="detail-field" key={k}><span>{label}</span><strong>{current.form[k]||'미입력'}</strong></div>)}</div></div><aside className="surface state-side"><div className="state-icon"><Clock3 size={24}/></div><h3>사건 조회 완료</h3><p>사건번호와 비밀번호로 조회한 사고 입력 정보입니다. AI 분석은 아직 실행되지 않습니다.</p><div className="state-separator"/><div className="state-line"><span>사건 상태</span><strong>{current.status}</strong></div><div className="state-line"><span>백엔드 연결</span><strong>Supabase 연결됨</strong></div><div className="state-line"><span>AI 분석</span><strong className="muted">미실행</strong></div><div className="state-separator"/><div className="state-info"><Info size={16}/> 공식 인정기준과 한문철TV 유사 사례 기반 분석 결과는 추후 서비스 연동 후 제공됩니다.</div></aside></div></>}
  </main><footer className="app-footer"><span>© 2026 SIBI. AI-powered traffic accident analysis.</span><span>Prototype v0.3 · React + Vite</span></footer></div>{toast&&<div className="toast"><CheckCircle2 size={17}/>{toast}<button onClick={()=>setToast('')}><X size={14}/></button></div>}</div>
}

createRoot(document.getElementById('root')).render(<App/>);
