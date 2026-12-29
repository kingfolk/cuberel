//! Files of the browser as an object store: a `File` that the user chose, or a
//! URL whose server answers range requests. Only the parts a query needs are
//! read.
use datafusion::{
    common::HashMap,
    object_store::{
        self, Attributes, CopyOptions, Extensions, GetOptions, GetResult, GetResultPayload,
        ListResult, MultipartUpload, ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions,
        PutPayload, PutResult, path::Path,
    },
};
use futures::{
    FutureExt, StreamExt, TryFutureExt,
    stream::{self, BoxStream},
};
use std::{
    fmt,
    future::Future,
    ops::Range,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};
use wasm_bindgen::{JsCast, prelude::*};

type Result<T> = object_store::Result<T>;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = Blob)]
    #[derive(Clone, Debug)]
    pub type Blob;
    #[wasm_bindgen(method, getter)]
    fn size(this: &Blob) -> f64;
    #[wasm_bindgen(method)]
    fn slice(this: &Blob, start: f64, end: f64) -> Blob;
    #[wasm_bindgen(method, catch, js_name = arrayBuffer)]
    async fn array_buffer(this: &Blob) -> std::result::Result<JsValue, JsValue>;

    type Response;
    #[wasm_bindgen(method, getter)]
    fn status(this: &Response) -> u16;
    #[wasm_bindgen(method, getter)]
    fn headers(this: &Response) -> Headers;
    #[wasm_bindgen(method, catch)]
    async fn blob(this: &Response) -> std::result::Result<JsValue, JsValue>;
    type Headers;
    #[wasm_bindgen(method)]
    fn get(this: &Headers, name: &str) -> Option<String>;

    #[wasm_bindgen(catch)]
    async fn fetch(url: &str, options: &JsValue) -> std::result::Result<JsValue, JsValue>;
}

/// A future of JavaScript in a place that asks for `Send`.
struct OneThread<F>(F);
// SAFETY: a build without the `atomics` feature has only one thread.
#[cfg(not(target_feature = "atomics"))]
unsafe impl<F> Send for OneThread<F> {}
impl<F: Future + Unpin> Future for OneThread<F> {
    type Output = F::Output;
    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<F::Output> {
        self.0.poll_unpin(context)
    }
}
fn one_thread<T>(future: impl Future<Output = T>) -> impl Future<Output = T> + Send {
    OneThread(Box::pin(future))
}

/// Why JavaScript refused.
fn refused(location: &Path, error: JsValue) -> object_store::Error {
    let error = match error.dyn_ref::<js_sys::Error>() {
        Some(error) => String::from(error.to_string()),
        None => format!("{error:?}"),
    };
    failed(location, error)
}
fn failed(location: &Path, error: String) -> object_store::Error {
    object_store::Error::Generic {
        store: "browser",
        source: format!("{location}: {error}").into(),
    }
}

/// `fetch` with one header.
async fn request(
    url: &str,
    method: &str,
    range: Option<Range<u64>>,
) -> std::result::Result<Response, JsValue> {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &"method".into(), &method.into())?;
    if let Some(range) = range {
        let headers = js_sys::Object::new();
        let value = format!("bytes={}-{}", range.start, range.end - 1);
        js_sys::Reflect::set(&headers, &"Range".into(), &value.into())?;
        js_sys::Reflect::set(&options, &"headers".into(), &headers)?;
    }
    Ok(fetch(url, &options).await?.unchecked_into())
}

#[derive(Clone, Debug)]
enum Source {
    Blob(Blob),
    Url(String),
}

/// A file, whose content is still where it was.
#[derive(Clone, Debug)]
pub struct Entry {
    meta: ObjectMeta,
    source: Source,
}

/// The files that the page has opened, by name.
#[derive(Debug, Default)]
pub struct BrowserFiles {
    entries: Mutex<HashMap<Path, Entry>>,
}

impl BrowserFiles {
    /// Have at `location` what [`Self::entry`] returned earlier, or nothing.
    pub fn restore(&self, location: &Path, entry: Option<Entry>) {
        let mut entries = self.entries.lock().unwrap();
        match entry {
            Some(entry) => entries.insert(location.clone(), entry),
            None => entries.remove(location),
        };
    }

    fn add(&self, name: &str, size: u64, source: Source) -> Path {
        let location = Path::from(name);
        let mut entries = self.entries.lock().unwrap();
        // Caches tell versions of a file apart by this time, and a second file
        // of this name may be as large and as old as the first one.
        let mut modified = js_sys::Date::now() as i64;
        if let Some(replaced) = entries.get(&location) {
            modified = modified.max(replaced.meta.last_modified.timestamp_millis() + 1);
        }
        let meta = ObjectMeta {
            location: location.clone(),
            last_modified: chrono::DateTime::from_timestamp_millis(modified).unwrap_or_default(),
            size,
            e_tag: None,
            version: None,
        };
        let entry = Entry { meta, source };
        entries.insert(location.clone(), entry);
        location
    }

    /// A `File` or another `Blob`. A second one of the same name replaces it.
    pub fn add_blob(&self, name: &str, blob: Blob) -> Path {
        self.add(name, blob.size() as u64, Source::Blob(blob))
    }

    /// A URL. Without the length of the file, or without range requests, the
    /// whole file is loaded now.
    pub async fn add_url(&self, name: &str, url: &str) -> Result<Path> {
        let location = Path::from(name);
        let refused = |e| refused(&location, e);
        let head = request(url, "HEAD", None).await.map_err(refused)?;
        let size = head
            .headers()
            .get("content-length")
            .and_then(|length| length.parse().ok())
            .filter(|&length: &u64| head.status() == 200 && length > 0);
        if let Some(size) = size {
            let probe = request(url, "GET", Some(0..1)).await.map_err(refused)?;
            if probe.status() == 206 {
                return Ok(self.add(name, size, Source::Url(url.into())));
            }
        }
        let all = request(url, "GET", None).await.map_err(refused)?;
        if all.status() != 200 {
            return Err(failed(&location, format!("HTTP {}", all.status())));
        }
        let blob = all.blob().await.map_err(refused)?;
        Ok(self.add_blob(name, blob.unchecked_into()))
    }

    pub fn entry(&self, location: &Path) -> Result<Entry> {
        let entries = self.entries.lock().unwrap();
        entries
            .get(location)
            .cloned()
            .ok_or_else(|| object_store::Error::NotFound {
                path: location.to_string(),
                source: "the page has not opened it".into(),
            })
    }
}

impl Source {
    async fn read(self, location: &Path, range: Range<u64>) -> Result<Vec<u8>> {
        let refused = |e| refused(location, e);
        let blob = match self {
            Self::Blob(blob) => blob.slice(range.start as f64, range.end as f64),
            Self::Url(url) => {
                let answer = request(&url, "GET", Some(range.clone())).await;
                let answer = answer.map_err(refused)?;
                if answer.status() != 206 {
                    return Err(failed(location, format!("HTTP {}", answer.status())));
                }
                answer.blob().await.map_err(refused)?.unchecked_into()
            }
        };
        let bytes = blob.array_buffer().await.map_err(refused)?;
        let bytes = js_sys::Uint8Array::new(&bytes).to_vec();
        if bytes.len() as u64 != range.end - range.start {
            return Err(failed(location, "the file has changed".into()));
        }
        Ok(bytes)
    }
}

impl fmt::Display for BrowserFiles {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BrowserFiles")
    }
}

fn read_only<T>() -> Result<T> {
    Err(object_store::Error::NotSupported {
        source: "files of the browser are only read".into(),
    })
}

#[async_trait::async_trait]
impl ObjectStore for BrowserFiles {
    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        let Entry { meta, source } = self.entry(location)?;
        options.check_preconditions(&meta)?;
        let range = match &options.range {
            Some(range) => range
                .as_range(meta.size)
                .map_err(|e| failed(location, e.to_string()))?,
            None => 0..meta.size,
        };
        let payload = if options.head {
            stream::empty().boxed()
        } else {
            let (location, range) = (location.clone(), range.clone());
            let read = async move { source.read(&location, range).await };
            stream::once(one_thread(read).map_ok(Into::into)).boxed()
        };
        Ok(GetResult {
            extensions: Extensions::default(),
            payload: GetResultPayload::Stream(payload),
            meta,
            range,
            attributes: Attributes::default(),
        })
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        let entries = self.entries.lock().unwrap();
        let found: Vec<_> = entries
            .values()
            .filter(|e| prefix.is_none_or(|p| e.meta.location.prefix_matches(p)))
            .map(|e| Ok(e.meta.clone()))
            .collect();
        stream::iter(found).boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        // Names have no directories.
        let objects = self.list(prefix).filter_map(|m| async { m.ok() }).collect();
        Ok(ListResult {
            extensions: Extensions::default(),
            common_prefixes: Vec::new(),
            objects: objects.await,
        })
    }

    async fn put_opts(&self, _: &Path, _: PutPayload, _: PutOptions) -> Result<PutResult> {
        read_only()
    }
    async fn put_multipart_opts(
        &self,
        _: &Path,
        _: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        read_only()
    }
    fn delete_stream(
        &self,
        _: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        stream::once(async { read_only() }).boxed()
    }
    async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> Result<()> {
        read_only()
    }
}

/// The store of every page, for the URLs of [`crate::FILES`].
pub fn shared() -> Arc<BrowserFiles> {
    thread_local! {
        static FILES: Arc<BrowserFiles> = Arc::default();
    }
    FILES.with(Arc::clone)
}
