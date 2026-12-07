# The 33 CLAUDE.md and AGENTS.md files in which a metric is a target

`targets_project_files.csv` records one reading of each file (column `reader`
says who read it). `use` is what the file does with the delivery metric:

- `value`: states a value to reach for the delivery of the project
  (`value` = `tier` when it repeats a threshold of the DORA reports, `own` otherwise);
- `direction`: names the metric as a criterion with no number;
- `track`: tells the agent to track, measure or optimize the metrics, with no value;
- `feeds`: asks the agent for an action that feeds a measurement (a label, a note);
- `other`: the metric belongs to something else than the delivery of the
  repository (the subject of the product, a book, a role description, a client).

## Reading by an author

`human/targets33_author.csv` holds the reading of one author, made from a sheet
without the labels above, with the rows shuffled (`human/targets33_order.csv`
maps the row numbers of that sheet to the files). `scripts/targets_human.py` compares
the two readings and writes `human/targets33_summary.json`. The paper reports
the author's counts.

The instructions of the author's sheet quoted passages of five of the 33 files
as examples of four categories, with the category the model had given them.
The agreement in `targets33_summary.json` is therefore computed on the other
28 files. The author also knew the totals of the model's reading, but not its
label for any other file.
