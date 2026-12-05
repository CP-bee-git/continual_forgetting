# Full dataset manifest

生成脚本：`程序/full_dataset_manifest.py`

```bash
python3 程序/full_dataset_manifest.py
```

默认输出：`数据集/full_dataset_manifest.json`。脚本只扫描本地已经存在的
`.mat`/`.csv` 数据文件，并把 `.zip`/`.rar`/`.pdf` 作为 `artifacts` 记录；不下载、
不读取 MAT/CSV 信号、不计算新的哈希，因此适合在正式训练前做文件覆盖审计。

## `record_status`

- `mapped_three_class`：可映射到共享三分类标签 `normal`、`inner_race`、`outer_race`。
- `unmapped_extra_class`：已识别但不属于三分类的记录，例如 CWRU `ball`、Ottawa
  `ball_fault`/`combined_fault`。
- `raw_record`：发现了数据文件，但现有清单和内置文件名/目录规则都不能可靠赋予标签。

现有清单优先，文件名/目录规则只用于补发现：CWRU 使用 CWRU manifest/raw inventory，
PU/SEU 使用域清单，其他数据集补扫本地原始目录中的全部 `.mat`/`.csv`。输出中的
`scope` 是 `local_available_files_only`，不是对远程数据源完整性的声明。

截至本地扫描时，当前目录可发现 327 个数据文件：299 个三分类记录、28 个已识别的
额外类别记录、0 个未映射记录。当前本地文件仍然不是六个远程数据源的完整下载：PU
是已存在的 K005/KI04/KA04 文件组，SEU 是当前存在的三个 `30_2` CSV，JNU/UESTC
也取决于本地目录中实际已保存的文件。要扩大覆盖，应先完成下载/解压，再重新运行脚本；
本脚本不会代为下载大文件。
