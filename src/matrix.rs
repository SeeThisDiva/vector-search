//! Contiguous row-major 2D matrix container for dense vectors and neighbor ID tables.

use std::mem;

use crate::error::{Result, VectorSearchError};

/// Flat, cache-friendly row-major 2D matrix of `rows x cols` elements.
#[derive(Debug, Clone, PartialEq)]
pub struct RowMatrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T> RowMatrix<T> {
    /// Creates an empty `(0, 0)` matrix.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            rows: 0,
            cols: 0,
            data: Vec::new(),
        }
    }

    /// Constructs a `RowMatrix` from dimensions and flat row-major backing storage.
    ///
    /// If `rows == 0` and `data` is empty, dimensions are normalized to `(0, 0)`.
    pub fn new(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        if rows == 0 {
            if !data.is_empty() {
                return Err(VectorSearchError::InvalidArgument(format!(
                    "RowMatrix with 0 rows must have empty data, got {} elements",
                    data.len()
                )));
            }
            return Ok(Self::empty());
        }
        if cols == 0 {
            if !data.is_empty() {
                return Err(VectorSearchError::InvalidArgument(format!(
                    "RowMatrix with 0 cols must have empty data, got {} elements",
                    data.len()
                )));
            }
            return Ok(Self {
                rows,
                cols: 0,
                data,
            });
        }
        let expected_len = rows.checked_mul(cols).ok_or_else(|| {
            VectorSearchError::InvalidArgument(format!(
                "Matrix dimensions overflow: rows={rows}, cols={cols}"
            ))
        })?;
        if data.len() != expected_len {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Matrix data length {} does not match rows ({rows}) * cols ({cols}) = {expected_len}",
                data.len()
            )));
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows (e.g., vector count `N` or query count `Q`).
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns (e.g., dimensionality `D` or neighbor count `K`).
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Shape tuple `(rows, cols)`.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Returns `true` if there are zero elements (`rows == 0 || cols == 0`).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Flat contiguous slice over all `rows * cols` elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Mutable flat slice over all `rows * cols` elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consumes the matrix and returns the underlying flat `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Returns a slice for row `r`.
    ///
    /// # Panics
    /// Panics if `r >= self.rows`.
    #[inline]
    #[must_use]
    pub fn row(&self, r: usize) -> &[T] {
        assert!(
            r < self.rows,
            "row index {r} out of bounds for {} rows",
            self.rows
        );
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    /// Checked row lookup returning `None` if `r >= self.rows`.
    #[inline]
    #[must_use]
    pub fn try_row(&self, r: usize) -> Option<&[T]> {
        if r >= self.rows {
            return None;
        }
        let start = r * self.cols;
        Some(&self.data[start..start + self.cols])
    }

    /// Iterator over contiguous row slices.
    pub fn iter_rows(&self) -> impl Iterator<Item = &[T]> {
        if self.cols == 0 {
            RowIter::Empty {
                remaining: self.rows,
            }
        } else {
            RowIter::Chunks(self.data.chunks_exact(self.cols))
        }
    }

    /// Heap payload memory footprint in bytes (`data.len() * size_of::<T>()`).
    #[inline]
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.data.len() * mem::size_of::<T>()
    }

    /// Heap payload memory footprint in mebibytes (MiB).
    #[inline]
    #[must_use]
    pub fn memory_mb(&self) -> f64 {
        self.memory_bytes() as f64 / (1024.0 * 1024.0)
    }
}

enum RowIter<'a, T> {
    Empty { remaining: usize },
    Chunks(std::slice::ChunksExact<'a, T>),
}

impl<'a, T> Iterator for RowIter<'a, T> {
    type Item = &'a [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Empty { remaining } => {
                if *remaining == 0 {
                    None
                } else {
                    *remaining -= 1;
                    Some(&[])
                }
            }
            Self::Chunks(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Empty { remaining } => (*remaining, Some(*remaining)),
            Self::Chunks(iter) => iter.size_hint(),
        }
    }
}

impl<T> ExactSizeIterator for RowIter<'_, T> {}

/// Validates that an `f32` base matrix is non-empty, fits within `max_rows` (e.g., `i32::MAX`
/// or `u32::MAX`), and contains only finite floating-point values.
pub(crate) fn validate_f32_base_matrix(
    base: &RowMatrix<f32>,
    max_rows: usize,
    max_rows_label: &str,
) -> Result<(usize, usize)> {
    let rows = base.rows();
    let cols = base.cols();
    if rows == 0 || cols == 0 {
        return Err(VectorSearchError::InvalidArgument(
            "base_vectors cannot be empty (rows and cols must be > 0)".to_string(),
        ));
    }
    if rows > max_rows {
        return Err(VectorSearchError::InvalidArgument(format!(
            "base_vectors row count {rows} exceeds {max_rows_label}"
        )));
    }
    if let Some(pos) = base.as_slice().iter().position(|v| !v.is_finite()) {
        let row = pos / cols;
        let col = pos % cols;
        return Err(VectorSearchError::InvalidArgument(format!(
            "base_vectors contains non-finite value (NaN/Inf) at ({row}, {col})"
        )));
    }
    Ok((rows, cols))
}

impl<T: Clone> RowMatrix<T> {
    /// Constructs a `RowMatrix` from nested row vectors, verifying uniform width.
    pub fn from_rows(rows: &[Vec<T>]) -> Result<Self> {
        if rows.is_empty() {
            return Ok(Self::empty());
        }
        let cols = rows[0].len();
        let total = rows.len().checked_mul(cols).ok_or_else(|| {
            VectorSearchError::InvalidArgument("RowMatrix::from_rows overflow".to_string())
        })?;
        let mut data = Vec::with_capacity(total);
        for (idx, row) in rows.iter().enumerate() {
            if row.len() != cols {
                return Err(VectorSearchError::InvalidArgument(format!(
                    "Ragged row {idx}: expected length {cols}, got {}",
                    row.len()
                )));
            }
            data.extend_from_slice(row);
        }
        Self::new(rows.len(), cols, data)
    }

    /// Returns a new matrix containing the first `max_rows.min(self.rows)` rows.
    #[must_use]
    pub fn slice_first_rows(&self, max_rows: usize) -> Self {
        if max_rows == 0 || self.rows == 0 {
            return Self::empty();
        }
        let take = max_rows.min(self.rows);
        let end = take * self.cols;
        Self {
            rows: take,
            cols: self.cols,
            data: self.data[..end].to_vec(),
        }
    }
}
