//! A release's checkpoint as a test writes one: a safetensors file, each
//! tensor under the name the release spells it, nothing typing it beyond
//! its element.

use std::path::PathBuf;

/// A safetensors file written at `finish`, its tensors in the order added.
pub struct Release {
    path: PathBuf,
    tensors: Vec<(String, &'static str, Vec<u64>, Vec<u8>)>,
}

impl Release {
    pub fn create(path: impl Into<PathBuf>) -> Result<Release, String> {
        Ok(Release {
            path: path.into(),
            tensors: Vec::new(),
        })
    }

    pub fn add(
        &mut self,
        name: impl Into<String>,
        shape: Vec<u64>,
        leaf: ztensor::Leaf,
        bytes: &[u8],
    ) -> Result<(), String> {
        let name = name.into();
        let dtype = match leaf {
            ztensor::Leaf::BF16 => "BF16",
            ztensor::Leaf::F16 => "F16",
            ztensor::Leaf::F32 => "F32",
            ztensor::Leaf::E4M3 => "F8_E4M3",
            ztensor::Leaf::E8M0 => "F8_E8M0",
            ztensor::Leaf::U8 => "U8",
            other => return Err(format!("{name}: no safetensors dtype holds {other:?}")),
        };
        self.tensors.push((name, dtype, shape, bytes.to_vec()));
        Ok(())
    }

    pub fn finish(self) -> Result<(), String> {
        let mut at = 0;
        let mut entries = Vec::new();
        for (name, dtype, shape, bytes) in &self.tensors {
            let end = at + bytes.len();
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{at},{end}]}}"#
            ));
            at = end;
        }
        let mut header = format!("{{{}}}", entries.join(",")).into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        for (_, _, _, bytes) in &self.tensors {
            file.extend_from_slice(bytes);
        }
        std::fs::write(&self.path, file).map_err(|why| format!("{:?}: {why}", self.path))
    }
}
