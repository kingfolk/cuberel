//! Experimental fixed-query feasibility probe; NOT a production execution path.
#[path = "support/sql_acceptance.rs"]
mod support;
use arrow_array::{Array, ArrayRef, Int32Array, Int64Array, RecordBatch};
use cuberel::{AggregateReadbackMode, Executor, datafusion::{AdapterOptions, SharedResources, SharedLimits, register}};
use datafusion::{execution::session_state::SessionStateBuilder, physical_plan::collect, prelude::{SessionConfig, SessionContext}};
use std::{ffi::{c_void,c_char,CString},sync::Arc,time::Instant};
use support::{Case,Fixture,Result,Workload,compare};
unsafe extern "C" {fn dlopen(path:*const c_char,mode:i32)->*mut c_void;fn dlsym(lib:*mut c_void,name:*const c_char)->*mut c_void;}
type Create=unsafe extern "C" fn()->*mut c_void;
type Run=unsafe extern "C" fn(*mut c_void,*const i32,*const i32,*const u8,*const u8,usize,u32,*mut i64,*mut f64)->i32;
fn elapsed(t:Instant)->f64 {t.elapsed().as_secs_f64()*1000.}
#[tokio::main]
async fn main()->Result<()> {
 let args:Vec<_>=std::env::args().collect();let mode=args[1].as_str();
 let rows:usize=args[2].parse()?;let batch:usize=args[3].parse()?;let samples:usize=args[4].parse()?;
 let nulls:usize=args.get(5).map(String::as_str).unwrap_or("20").parse()?;
 let f=Fixture::new(Case{rows,pass:50,nulls,batches:1,partitions:1})?;
 let expected=f.expected(Workload::Aggregate)?;
 let e=if mode=="datafusion" {None} else {Some(Executor::new(cubecl::Device::metal(Default::default())?.client())?.with_aggregate_readback_mode(AggregateReadbackMode::Batched))};
 let mut native:Option<(*mut c_void,Run)>=None;
 if mode.starts_with("native") {
  let path=CString::new(std::env::var("CEILING_DYLIB")?)?;
  unsafe {let lib=dlopen(path.as_ptr(),2);assert!(!lib.is_null());let c=dlsym(lib,c"ceiling_create".as_ptr());let r=dlsym(lib,c"ceiling_run".as_ptr());assert!(!c.is_null()&&!r.is_null());let create:Create=std::mem::transmute(c);native=Some((create(),std::mem::transmute(r)));}
 }
 println!("mode,rows,batch,nulls,sample,prepare_ms,execute_ms,total_ms,native_wall_ms,copy_ms,gpu_ms,launches,upload_bytes,readback_bytes");
 for s in 0..=samples {
  // Match original session, registration, SQL parse/optimizer and Cube placement.
  let t=Instant::now();
  let resources=SharedResources::new(SharedLimits::default());
  let options=e.as_ref().map(|e|AdapterOptions::with_resources(e.clone(),resources.clone())).unwrap_or_default();
  let builder=SessionStateBuilder::new_with_default_features().with_config(SessionConfig::new().with_target_partitions(1).with_batch_size(batch));
  let ctx=SessionContext::new_with_state(register(builder,options).build());f.register(&ctx)?;
  let plan=ctx.sql(&Workload::Aggregate.sql(50)).await?.create_physical_plan().await?;
  let prepare=elapsed(t);let before=e.as_ref().map(Executor::stats).unwrap_or_default();let t=Instant::now();
  let mut times=[0.;3];
  let out=if let Some((native,run))=native {
   // Only this exact integer aggregate is implemented. Same Arrow source every
   // time; copies, submission, checked completion, host merge and Arrow output timed.
   let x=f.input.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
   let y=f.input.column(2).as_any().downcast_ref::<Int32Array>().unwrap();
   let all_valid=vec![255u8;(rows+10)/8];
   let xn=x.nulls();let yn=y.nulls();
   let xp=xn.map(|b|b.inner().values()).unwrap_or(&all_valid);
   let yp=yn.map(|b|b.inner().values()).unwrap_or(&all_valid);
   let xo=xn.map(|b|b.offset()).unwrap_or(3);let yo=yn.map(|b|b.offset()).unwrap_or(3);assert_eq!(xo,yo);
   let mut r=[0i64;5];
   let rc=unsafe {run(native,x.values().as_ptr(),y.values().as_ptr(),xp.as_ptr(),yp.as_ptr(),rows,xo as u32,r.as_mut_ptr(),times.as_mut_ptr())};assert_eq!(rc,0);
   let valid=r[2]!=0;
   let cols:Vec<ArrayRef>=vec![Arc::new(Int64Array::from(vec![valid.then_some(r[0])])),Arc::new(Int64Array::from(vec![r[1]])),Arc::new(Int64Array::from(vec![r[2]])),Arc::new(Int32Array::from(vec![valid.then_some(r[3] as i32)])),Arc::new(Int32Array::from(vec![valid.then_some(r[4] as i32)]))];
   vec![RecordBatch::try_new(plan.schema(),cols)?]
  } else {collect(plan.clone(),ctx.task_ctx()).await?};
  let execute=elapsed(t);compare(&plan.schema(),&out,&expected,false)?;
  let after=e.as_ref().map(Executor::stats).unwrap_or_default();
  println!("{mode},{rows},{batch},{nulls},{s},{prepare:.9},{execute:.9},{:.9},{:.9},{:.9},{:.9},{},{},{}",prepare+execute,times[0],times[1],times[2],after.kernel_launches-before.kernel_launches,after.upload_bytes-before.upload_bytes,after.readback_bytes-before.readback_bytes);
 }
 Ok(())
}
