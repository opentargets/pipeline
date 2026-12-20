WITH
    ? AS q_offset,
    ? AS q_limit,
    CAST(? AS UInt64) AS query_id,
    (SELECT count() FROM {{table}} WHERE {{where}}) AS total,
    paged AS
    (
        SELECT {{columns}}
        FROM {{table}}
        WHERE {{where}}
        ORDER BY {{order_by}}
        LIMIT q_limit OFFSET q_offset
    )
SELECT
    query_id,
    tuple(
        CAST(total AS UInt64),
        groupArray(tuple(*)) AS rows
    )
FROM {{rows}}
GROUP BY query_id
