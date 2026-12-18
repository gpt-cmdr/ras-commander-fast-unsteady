//! Little-endian binary encoding of the state a diffusion-wave step carries to the next one,
//! for the opt-in slab checkpoints (`model::slab`).
//!
//! Every value is written with its exact bits, so a state that is saved and loaded continues
//! the run it came from.

/// Appends values to a byte buffer.
#[derive(Default)]
pub(crate) struct Writer(pub(crate) Vec<u8>);

impl Writer {
    pub(crate) fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn i64(&mut self, value: i64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    pub(crate) fn f64(&mut self, value: f64) {
        self.u64(value.to_bits());
    }
    pub(crate) fn f64s(&mut self, values: &[f64]) {
        self.u64(values.len() as u64);
        self.0.reserve(values.len() * 8);
        for &value in values {
            self.f64(value);
        }
    }
    pub(crate) fn f32s(&mut self, values: &[f32]) {
        self.u64(values.len() as u64);
        self.0.reserve(values.len() * 4);
        for &value in values {
            self.0.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
}

/// Reads values back in the order they were written.
pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }
    fn take(&mut self, len: usize) -> Result<&'a [u8], String> {
        if len > self.bytes.len() {
            return Err("truncated state file".into());
        }
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        Ok(head)
    }
    pub(crate) fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub(crate) fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub(crate) fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
    /// Fill `out`, whose length must equal the saved one.
    pub(crate) fn f64s_into(&mut self, out: &mut [f64]) -> Result<(), String> {
        let bytes = self.array(out.len(), 8)?;
        for (value, &chunk) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
            *value = f64::from_bits(u64::from_le_bytes(chunk));
        }
        Ok(())
    }
    /// Fill `out`, whose length must equal the saved one.
    pub(crate) fn f32s_into(&mut self, out: &mut [f32]) -> Result<(), String> {
        let bytes = self.array(out.len(), 4)?;
        for (value, &chunk) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *value = f32::from_bits(u32::from_le_bytes(chunk));
        }
        Ok(())
    }
    fn array(&mut self, len: usize, width: usize) -> Result<&'a [u8], String> {
        let saved = self.u64()?;
        if saved != len as u64 {
            return Err(format!(
                "state file array holds {saved} values, this model needs {len}"
            ));
        }
        self.take(len * width)
    }
    pub(crate) fn bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        self.take(len)
    }
    pub(crate) fn finish(&self) -> Result<(), String> {
        if self.bytes.is_empty() {
            Ok(())
        } else {
            Err("trailing bytes in state file".into())
        }
    }
}
