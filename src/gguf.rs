use crate::q8;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{self, BufReader, Read},
    path::{Path, PathBuf},
};

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
const MAX_HEADER: u64 = 128 << 20;
const MAX_TENSORS: u64 = 100_000;
const MAX_METADATA: u64 = 100_000;
const MAX_INLINE_ARRAY_LEN: u64 = 64;

pub(crate) const F32: u32 = 0;
pub(crate) const BF16: u32 = 30;
pub(crate) const METADATA_I32: u32 = 5;
pub(crate) const METADATA_BOOL: u32 = 7;
pub(crate) const METADATA_STRING: u32 = 8;
pub(crate) const METADATA_U64: u32 = 10;

pub(crate) struct ArrayMetadata {
    pub(crate) element_type: u32,
    pub(crate) count: u64,
    // Large arrays and tokenizer data retain only their descriptors.
    pub(crate) values: Option<Vec<u8>>,
}

pub(crate) enum MetadataValue {
    Float(f32),
    Text(String),
    Array(ArrayMetadata),
}

#[derive(Debug)]
pub struct Tensor {
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: Option<u64>,
}

pub struct ModelFile {
    file: File,
    path: PathBuf,
    file_len: u64,
    pub architecture: String,
    pub integers: BTreeMap<String, u64>,
    pub tensors: BTreeMap<String, Tensor>,
    pub(crate) metadata: BTreeMap<String, MetadataValue>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct FileRange {
    offset: u64,
    size: usize,
}

impl FileRange {
    pub(crate) fn offset(self) -> u64 {
        self.offset
    }

    pub(crate) fn len(self) -> usize {
        self.size
    }
}

struct Header {
    reader: BufReader<File>,
    limit: u64,
    position: u64,
}

impl Header {
    fn ensure(&self, n: u64) -> io::Result<()> {
        if n > self.limit - self.position {
            return Err(invalid("GGUF header exceeds file or parser budget"));
        }
        Ok(())
    }
    fn bin<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.read(&mut b)?;
        Ok(b)
    }
    fn read(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let size = buf.len() as u64;
        self.ensure(size)?;
        self.reader.read_exact(buf)?;
        self.position += size;
        Ok(())
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bin()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bin()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()?;
        if len > (1 << 20) {
            return Err(invalid("GGUF string exceeds parser budget"));
        }
        self.ensure(len)?;
        let mut b = vec![0; len as usize];
        self.read(&mut b)?;
        String::from_utf8(b).map_err(|_| invalid("invalid UTF-8 in GGUF"))
    }
    fn skip(&mut self, n: u64) -> io::Result<()> {
        self.ensure(n)?;
        self.reader.seek_relative(n as i64)?;
        self.position += n;
        Ok(())
    }
    fn skip_string(&mut self) -> io::Result<()> {
        let len = self.u64()?;
        self.skip(len)
    }
    fn skip_value(&mut self, tag: u32, depth: u8) -> io::Result<()> {
        match tag {
            METADATA_STRING => self.skip_string(),
            9 if depth < 4 => {
                let elem = self.u32()?;
                let count = self.u64()?;
                self.skip_array(elem, count, depth)
            }
            _ => self.skip(fixed_size(tag).ok_or_else(|| invalid("unknown GGUF value type"))?),
        }
    }

    fn skip_array(&mut self, elem: u32, count: u64, depth: u8) -> io::Result<()> {
        if let Some(size) = fixed_size(elem) {
            return self.skip(
                count
                    .checked_mul(size)
                    .ok_or_else(|| invalid("array overflow"))?,
            );
        }
        if !matches!(elem, METADATA_STRING | 9) || count > 2_000_000 {
            return Err(invalid("unsupported GGUF array"));
        }
        for _ in 0..count {
            self.skip_value(elem, depth + 1)?;
        }
        Ok(())
    }

    fn array_metadata(&mut self, keep_values: bool) -> io::Result<ArrayMetadata> {
        let element_type = self.u32()?;
        let count = self.u64()?;
        let values = match fixed_size(element_type) {
            Some(size) if keep_values && count <= MAX_INLINE_ARRAY_LEN => {
                let mut bytes = vec![0; (count * size) as usize];
                self.read(&mut bytes)?;
                Some(bytes)
            }
            _ => {
                self.skip_array(element_type, count, 0)?;
                None
            }
        };
        Ok(ArrayMetadata {
            element_type,
            count,
            values,
        })
    }
}

fn fixed_size(tag: u32) -> Option<u64> {
    Some(match tag {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

fn tensor_bytes(kind: u32, dims: &[u64]) -> io::Result<Option<u64>> {
    let (block, bytes) = match kind {
        F32 => (1, 4),
        1 | BF16 => (1, 2), // F16 / BF16
        q8::GGML_TYPE => (q8::BLOCK_ELEMS as u64, q8::BLOCK_BYTES as u64),
        _ => return Ok(None),
    };
    if dims[0] % block != 0 {
        return Err(invalid("tensor row is not a multiple of quant block size"));
    }
    let row = (dims[0] / block)
        .checked_mul(bytes)
        .ok_or_else(|| invalid("row overflow"))?;
    dims[1..]
        .iter()
        .try_fold(row, |size, d| {
            size.checked_mul(*d)
                .ok_or_else(|| invalid("tensor size overflow"))
        })
        .map(Some)
}

impl ModelFile {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let len = file.metadata()?.len();
        let mut h = Header {
            reader: BufReader::new(file.try_clone()?),
            limit: len.min(MAX_HEADER),
            position: 0,
        };
        if &h.bin::<4>()? != b"GGUF" || h.u32()? != 3 {
            return Err(invalid("expected little-endian GGUF v3"));
        }
        let tensor_count = h.u64()?;
        let meta_count = h.u64()?;
        if tensor_count == 0 || tensor_count > MAX_TENSORS || meta_count > MAX_METADATA {
            return Err(invalid("invalid GGUF entry count"));
        }
        let mut architecture = None;
        let mut integers = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        let mut seen_profile_keys = BTreeSet::new();
        for _ in 0..meta_count {
            let key = h.string()?;
            if key.len() > 1024 {
                return Err(invalid("GGUF key exceeds parser budget"));
            }
            let tag = h.u32()?;
            let profile_key = key.starts_with("qwen4exp.");
            let tokenizer_key = matches!(
                key.as_str(),
                "tokenizer.ggml.model"
                    | "tokenizer.ggml.pre"
                    | "tokenizer.ggml.tokens"
                    | "tokenizer.ggml.token_type"
                    | "tokenizer.ggml.merges"
            );
            if (profile_key || tokenizer_key) && !seen_profile_keys.insert(key.clone()) {
                return Err(invalid(&format!("duplicate GGUF metadata key {key}")));
            }
            if key == "general.architecture" {
                if tag != METADATA_STRING || architecture.is_some() {
                    return Err(invalid("invalid or duplicate architecture"));
                }
                architecture = Some(h.string()?);
            } else if tag == 4 || tag == METADATA_U64 {
                let value = if tag == 4 {
                    u64::from(h.u32()?)
                } else {
                    h.u64()?
                };
                if integers.insert(key, value).is_some() {
                    return Err(invalid("duplicate numeric metadata key"));
                }
            } else if tag == 9 && (profile_key || tokenizer_key) {
                metadata.insert(key, MetadataValue::Array(h.array_metadata(profile_key)?));
            } else if tag == 6 && profile_key {
                metadata.insert(key, MetadataValue::Float(f32::from_le_bytes(h.bin()?)));
            } else if tag == METADATA_STRING && tokenizer_key {
                metadata.insert(key, MetadataValue::Text(h.string()?));
            } else {
                h.skip_value(tag, 0)?;
            }
        }
        let alignment = *integers.get("general.alignment").unwrap_or(&32);
        if alignment < 8 || alignment > (1 << 20) || !alignment.is_power_of_two() {
            return Err(invalid("invalid GGUF alignment"));
        }
        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = h.string()?;
            if name.len() > 1024 {
                return Err(invalid("tensor name exceeds parser budget"));
            }
            let rank = h.u32()?;
            if !(1..=4).contains(&rank) {
                return Err(invalid("invalid tensor rank"));
            }
            let mut dims = Vec::with_capacity(rank as usize);
            for _ in 0..rank {
                let d = h.u64()?;
                if d == 0 {
                    return Err(invalid("zero tensor dimension"));
                }
                dims.push(d);
            }
            let kind = h.u32()?;
            let offset = h.u64()?;
            if offset % alignment != 0 {
                return Err(invalid("unaligned GGUF tensor offset"));
            }
            let bytes = tensor_bytes(kind, &dims)?;
            if tensors
                .insert(
                    name,
                    Tensor {
                        dims,
                        kind,
                        offset,
                        bytes,
                    },
                )
                .is_some()
            {
                return Err(invalid("duplicate GGUF tensor name"));
            }
        }
        let data = h
            .position
            .checked_add(alignment - 1)
            .ok_or_else(|| invalid("GGUF header overflow"))?
            & !(alignment - 1);
        let mut spans = Vec::with_capacity(tensors.len());
        for t in tensors.values_mut() {
            t.offset = data
                .checked_add(t.offset)
                .ok_or_else(|| invalid("tensor offset overflow"))?;
            let end = t
                .offset
                .checked_add(t.bytes.unwrap_or(1))
                .ok_or_else(|| invalid("tensor range overflow"))?;
            if end > len {
                return Err(invalid("GGUF tensor range past end of file"));
            }
            spans.push((t.offset, end));
        }
        spans.sort_unstable();
        if spans.windows(2).any(|p| p[0].1 > p[1].0) {
            return Err(invalid("overlapping GGUF tensors"));
        }
        Ok(Self {
            file,
            path,
            file_len: len,
            architecture: architecture.ok_or_else(|| invalid("missing GGUF architecture"))?,
            integers,
            tensors,
            metadata,
        })
    }

    pub fn read_tensor_slice(&self, name: &str, at: u64, buf: &mut [u8]) -> io::Result<()> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| invalid("tensor not found"))?;
        let range = self.tensor_range(t, at, buf.len())?;
        self.read_range(range, buf)
    }

    /// Path the file was opened from, for opening additional handles.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn tensor_range(&self, t: &Tensor, at: u64, size: usize) -> io::Result<FileRange> {
        let tensor_size = t
            .bytes
            .ok_or_else(|| invalid("tensor encoding does not support slice reads"))?;
        let end = at
            .checked_add(size as u64)
            .filter(|&end| end <= tensor_size)
            .ok_or_else(|| invalid("read exceeds tensor range"))?;
        t.offset
            .checked_add(end)
            .filter(|&end| end <= self.file_len)
            .ok_or_else(|| invalid("read exceeds indexed file size"))?;
        Ok(FileRange {
            offset: t.offset + at,
            size,
        })
    }

    pub(crate) fn read_range(&self, range: FileRange, buf: &mut [u8]) -> io::Result<()> {
        if range.size != buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "buffer size differs from file range",
            ));
        }
        // On Windows seek_read may change the shared cursor; all access below is positional.
        read_at(&self.file, range.offset, buf)
    }
}

#[cfg(windows)]
fn read_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn read_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(test)]
pub(crate) mod fixture {
    use super::*;
    use std::{
        fs::OpenOptions,
        io::Write,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    pub(crate) const TENSOR: &str = "test.weight";
    pub(crate) const ROWS: [i8; 3] = [1, 2, -1];
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    pub(crate) struct Fixture(pub(crate) PathBuf);

    impl Fixture {
        pub(crate) fn new() -> Self {
            Self::with_metadata(0, &[])
        }

        pub(crate) fn with_metadata(extra_count: u64, extra: &[u8]) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("nova-gguf-{}-{id}.gguf", std::process::id()));
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            let fixture = Self(path);
            let mut header = b"GGUF".to_vec();
            header.extend(3_u32.to_le_bytes());
            header.extend(1_u64.to_le_bytes());
            header.extend((3 + extra_count).to_le_bytes());
            push_string(&mut header, "general.architecture");
            header.extend(8_u32.to_le_bytes());
            push_string(&mut header, "qwen4_moe");
            push_string(&mut header, "general.alignment");
            header.extend(4_u32.to_le_bytes());
            header.extend(64_u32.to_le_bytes());
            push_string(&mut header, "test.ignored_array");
            header.extend(9_u32.to_le_bytes()); // array
            header.extend(0_u32.to_le_bytes()); // u8 element
            header.extend(9000_u64.to_le_bytes()); // exceeds the default read buffer
            header.resize(header.len() + 9000, 0);
            header.extend_from_slice(extra);
            push_string(&mut header, TENSOR);
            header.extend(3_u32.to_le_bytes());
            header.extend((q8::BLOCK_ELEMS as u64).to_le_bytes());
            header.extend(1_u64.to_le_bytes());
            header.extend((ROWS.len() as u64).to_le_bytes());
            header.extend(q8::GGML_TYPE.to_le_bytes());
            header.extend(0_u64.to_le_bytes());
            header.resize(header.len().next_multiple_of(64), 0);
            file.write_all(&header).unwrap();
            for value in ROWS {
                file.write_all(&0x3c00_u16.to_le_bytes()).unwrap();
                file.write_all(&[value as u8; q8::BLOCK_ELEMS]).unwrap();
            }
            fixture
        }

        pub(crate) fn open(&self) -> ModelFile {
            ModelFile::open(&self.0).unwrap()
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    pub(super) fn push_string(buf: &mut Vec<u8>, value: &str) {
        buf.extend((value.len() as u64).to_le_bytes());
        buf.extend_from_slice(value.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::{fixture::*, *};

    #[test]
    fn index_after_skip_and_validate_complete_read_range() {
        let fixture = Fixture::new();
        let mut model = fixture.open();
        let mut block = [0; q8::BLOCK_BYTES];
        let size = (block.len() * ROWS.len()) as u64;
        assert_eq!(model.tensors[TENSOR].offset % 64, 0);
        model
            .read_tensor_slice(TENSOR, size - block.len() as u64, &mut block)
            .unwrap();
        assert_eq!(&block[2..], &[255; q8::BLOCK_ELEMS]);
        assert!(model
            .read_tensor_slice(TENSOR, size - 1, &mut block)
            .is_err());
        assert!(model
            .read_tensor_slice(TENSOR, u64::MAX, &mut block)
            .is_err());
        assert!(model.read_tensor_slice(TENSOR, size, &mut []).is_ok());
        model.tensors.get_mut(TENSOR).unwrap().offset = u64::MAX;
        assert!(model.read_tensor_slice(TENSOR, 0, &mut block).is_err());
    }

    #[test]
    fn retains_small_profile_arrays_and_only_tokenizer_array_headers() {
        let mut extra = Vec::new();
        push_string(&mut extra, "qwen4exp.attention.recurrent_layers");
        extra.extend(9_u32.to_le_bytes());
        extra.extend(METADATA_BOOL.to_le_bytes());
        extra.extend(4_u64.to_le_bytes());
        extra.extend([1, 1, 1, 0]);

        push_string(&mut extra, "tokenizer.ggml.tokens");
        extra.extend(9_u32.to_le_bytes());
        extra.extend(METADATA_STRING.to_le_bytes());
        extra.extend(2_u64.to_le_bytes());
        push_string(&mut extra, "x");
        push_string(&mut extra, "y");

        push_string(&mut extra, "qwen4exp.test_large");
        extra.extend(9_u32.to_le_bytes());
        extra.extend(METADATA_I32.to_le_bytes());
        extra.extend((MAX_INLINE_ARRAY_LEN + 1).to_le_bytes());
        extra.resize(extra.len() + (MAX_INLINE_ARRAY_LEN as usize + 1) * 4, 0);

        let fixture = Fixture::with_metadata(3, &extra);
        let model = fixture.open();
        let array = |key| match &model.metadata[key] {
            MetadataValue::Array(array) => array,
            _ => panic!("expected array for {key}"),
        };
        let recurrent = array("qwen4exp.attention.recurrent_layers");
        assert_eq!(recurrent.element_type, METADATA_BOOL);
        assert_eq!(recurrent.count, 4);
        assert_eq!(recurrent.values.as_deref(), Some([1, 1, 1, 0].as_slice()));
        let tokens = array("tokenizer.ggml.tokens");
        assert_eq!(tokens.element_type, METADATA_STRING);
        assert_eq!(tokens.count, 2);
        assert!(tokens.values.is_none());
        assert!(array("qwen4exp.test_large").values.is_none());
        assert!(model.tensors.contains_key(TENSOR));
    }
}
