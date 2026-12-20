-- {data} is hits.parquet or a directory of its parts. Strings are stored as
-- plain bytes and EventDate as days since 1970.
SET datafusion.execution.parquet.binary_as_string = true;
CREATE EXTERNAL TABLE files STORED AS PARQUET LOCATION '{data}';
CREATE VIEW hits AS SELECT * EXCEPT ("EventDate"), CAST(CAST("EventDate" AS INTEGER) AS DATE) AS "EventDate" FROM files;
