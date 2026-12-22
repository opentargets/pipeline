use std::{collections::HashMap, hash::Hash};

use async_graphql::Error;
use moka::future::Cache;

use crate::config::{CACHE_ENTITY_CAPACITY, DEFAULT_CLICKHOUSE_FETCH_CHUNK};

#[must_use]
pub fn entity_cache<
    V: Clone + Send + Sync + 'static,
    K: Clone + Eq + Hash + Send + Sync + 'static,
>() -> Cache<K, Option<V>> {
    Cache::builder().max_capacity(CACHE_ENTITY_CAPACITY).build()
}

pub trait CachedLoader {
    type Key: Clone + Eq + Hash + Send + Sync + 'static;
    type Value: Clone + Send + Sync + 'static;

    fn cache(&self) -> &Cache<Self::Key, Option<Self::Value>>;
    fn key_of(v: &Self::Value) -> Self::Key;

    #[allow(async_fn_in_trait)]
    async fn fetch(&self, misses: &[Self::Key]) -> Result<Vec<Self::Value>, Error>;

    #[allow(async_fn_in_trait)]
    #[tracing::instrument(
        skip_all,
        level = "debug",
        fields(
            keys = keys.len(),
            hits = tracing::field::Empty,
            misses = tracing::field::Empty,
        )
    )]
    async fn load_cached(
        &self,
        keys: &[Self::Key],
    ) -> Result<HashMap<Self::Key, Self::Value>, Error> {
        let mut result = HashMap::new();
        let mut misses = Vec::new();

        // first, we fill the result with cached values, and collect misses
        for key in keys {
            match self.cache().get(key).await {
                Some(Some(value)) => {
                    result.insert(key.clone(), value.clone());
                }
                Some(None) => {}
                None => misses.push(key.clone()),
            }
        }

        // log cache stats
        let span = tracing::Span::current();
        span.record("hits", result.len());
        span.record("misses", misses.len());

        // if there are no misses, we're done
        if misses.is_empty() {
            return Ok(result);
        }

        // otherwise, we fetch the missing values, a chunk at a time: one `load_many` reaches here
        // as a single batch, whatever the loader's `max_batch_size`
        let mut index: HashMap<Self::Key, Self::Value> = HashMap::with_capacity(misses.len());
        for chunk in misses.chunks(DEFAULT_CLICKHOUSE_FETCH_CHUNK) {
            index.extend(
                self.fetch(chunk)
                    .await?
                    .into_iter()
                    .map(|v| (Self::key_of(&v), v)),
            );
        }
        for key in &misses {
            match index.remove(key) {
                Some(v) => {
                    self.cache().insert(key.clone(), Some(v.clone())).await;
                    result.insert(key.clone(), v);
                }
                None => {
                    self.cache().insert(key.clone(), None).await;
                }
            }
        }

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    struct Chunked {
        cache: Cache<u32, Option<u32>>,
        sizes: Mutex<Vec<usize>>,
    }

    impl CachedLoader for Chunked {
        type Key = u32;
        type Value = u32;

        fn cache(&self) -> &Cache<u32, Option<u32>> { &self.cache }
        fn key_of(v: &u32) -> u32 { *v }

        async fn fetch(&self, misses: &[u32]) -> Result<Vec<u32>, Error> {
            self.sizes.lock().unwrap().push(misses.len());
            // odd keys don't exist
            Ok(misses.iter().copied().filter(|k| k % 2 == 0).collect())
        }
    }

    #[tokio::test]
    async fn misses_are_fetched_in_chunks() {
        let loader = Chunked {
            cache: entity_cache(),
            sizes: Mutex::new(Vec::new()),
        };
        let n = u32::try_from(2 * DEFAULT_CLICKHOUSE_FETCH_CHUNK + 1).unwrap();
        let keys: Vec<u32> = (0..n).collect();

        let found = loader.load_cached(&keys).await.unwrap();

        assert_eq!(
            *loader.sizes.lock().unwrap(),
            [
                DEFAULT_CLICKHOUSE_FETCH_CHUNK,
                DEFAULT_CLICKHOUSE_FETCH_CHUNK,
                1
            ]
        );
        assert_eq!(found.len(), keys.len().div_ceil(2));
        // all cached now, found or not: no more fetches
        loader.load_cached(&keys).await.unwrap();
        assert_eq!(loader.sizes.lock().unwrap().len(), 3);
    }
}
