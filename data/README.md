Data are downloaded on first use by `ottransport.data.fetch_card_krueger()` and `fetch_acs_pums()`, or all at once by
`make data`, into this folder or into `$OT_DATA_DIR`. Every file is checked against a pinned SHA-256. If the source
rejects a request (the Census Bureau's site sometimes returns an error page), the downloader falls back to the
Internet Archive's copy of the same URL, which is kept only if its checksum matches. Nothing in this folder is
committed. Do not put restricted data (e.g. MIMIC) here; see the top-level README.
