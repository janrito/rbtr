# Index summary

| metric          | value   |
| --------------- | ------- |
| chunks          | 173,470 |
| chunk locations | 175,935 |
| edges           | 141,021 |

## Repos

| repo               | chunks | locations | edges |
| ------------------ | ------ | --------- | ----- |
| anthropics__skills | 5418   | 6749      | 1736  |
| astral-sh__uv      | 35794  | 36053     | 26138 |
| badlogic__pi-mono  | 30143  | 30164     | 29634 |
| django__django     | 94864  | 95707     | 80459 |
| rbtr__rbtr         | 7251   | 7262      | 3054  |

## Chunk kinds

| kind          | n     | outbound_edges | inbound_edges |
| ------------- | ----- | -------------- | ------------- |
| method        | 38238 | 48510          | 33877         |
| import        | 36572 | 61496          | 0             |
| doc_section   | 24904 | 0              | 11279         |
| class         | 18442 | 15730          | 50598         |
| config_key    | 16669 | 364            | 8909          |
| function      | 12182 | 9296           | 29647         |
| fragment      | 9472  | 222            | 0             |
| variable      | 8158  | 979            | 6690          |
| comment       | 4229  | 0              | 0             |
| test_function | 2679  | 4135           | 0             |
| raw_chunk     | 1097  | 0              | 21            |
| statement     | 828   | 289            | 0             |

## Languages

| lang            | n     | outbound_edges | inbound_edges |
| --------------- | ----- | -------------- | ------------- |
| python          | 64828 | 77259          | 81909         |
| rust            | 26137 | 21647          | 21670         |
| rst             | 19577 | 6004           | 1584          |
| typescript      | 16312 | 12606          | 16001         |
| json            | 16186 | 364            | 7870          |
| markdown        | 15431 | 0              | 9198          |
| html            | 4545  | 194            | 13            |
| javascript      | 3028  | 823            | 1061          |
| css             | 2061  | 2              | 2             |
| bash            | 1352  | 0              | 654           |
| toml            | 1101  | 419            | 994           |
| plaintext       | 1086  | 0              | 19            |
| markdown_inline | 950   | 21702          | 0             |
| yaml            | 340   | 0              | 45            |
| java            | 204   | 0              | 0             |
| go              | 132   | 0              | 0             |
| sql             | 90    | 0              | 0             |
| ruby            | 85    | 1              | 1             |
| c               | 25    | 0              | 0             |

## Fragments

Code no query pattern names, per language: its fragments, the lines
they hold, the lines all its chunks hold, and the share.

| lang       | fragments | fragment_lines | chunk_lines | share |
| ---------- | --------- | -------------- | ----------- | ----- |
| typescript | 1307      | 19518          | 182107      | 10.7% |
| rst        | 979       | 14538          | 181929      | 8.0%  |
| javascript | 966       | 10152          | 36256       | 28.0% |
| html       | 3695      | 3675           | 9770        | 37.6% |
| rust       | 962       | 1220           | 410841      | 0.3%  |
| json       | 792       | 1161           | 20516       | 5.7%  |
| python     | 387       | 908            | 544591      | 0.2%  |
| markdown   | 141       | 884            | 449211      | 0.2%  |
| go         | 73        | 520            | 654         | 79.5% |
| java       | 73        | 360            | 495         | 72.7% |
| ruby       | 46        | 227            | 277         | 81.9% |
| toml       | 16        | 117            | 8436        | 1.4%  |
| yaml       | 4         | 25             | 8610        | 0.3%  |
| css        | 7         | 20             | 6602        | 0.3%  |
| sql        | 15        | 19             | 713         | 2.7%  |
| bash       | 7         | 9              | 3145        | 0.3%  |
| c          | 2         | 5              | 69          | 7.2%  |

The node types holding the most fragment lines, per language. A
fragment holding several types counts toward each.

| lang       | node_type                    | fragments | fragment_lines |
| ---------- | ---------------------------- | --------- | -------------- |
| bash       | command                      | 7         | 9              |
| c          | declaration                  | 1         | 4              |
| c          | identifier                   | 1         | 1              |
| css        | at_rule                      | 3         | 11             |
| css        | ERROR                        | 4         | 7              |
| css        | import_statement             | 1         | 3              |
| go         | if_statement                 | 39        | 402            |
| go         | short_var_declaration        | 41        | 343            |
| go         | for_statement                | 10        | 85             |
| go         | assignment_statement         | 9         | 60             |
| go         | labeled_statement            | 2         | 38             |
| html       | ERROR                        | 1869      | 1875           |
| html       | start_tag                    | 1381      | 1666           |
| html       | text                         | 387       | 1588           |
| html       | element                      | 148       | 696            |
| html       | end_tag                      | 75        | 341            |
| java       | local_variable_declaration   | 37        | 230            |
| java       | expression_statement         | 15        | 58             |
| java       | enhanced_for_statement       | 10        | 55             |
| java       | identifier                   | 15        | 29             |
| java       | try_with_resources_statement | 2         | 27             |
| javascript | expression_statement         | 595       | 5696           |
| javascript | pair                         | 59        | 2434           |
| javascript | lexical_declaration          | 94        | 1907           |
| javascript | comment                      | 114       | 1551           |
| javascript | if_statement                 | 67        | 933            |
| json       | comment                      | 11        | 18             |
| json       | array                        | 3         | 11             |
| json       | ERROR                        | 7         | 8              |
| json       | string                       | 7         | 8              |
| markdown   | section                      | 104       | 673            |
| markdown   | minus_metadata               | 82        | 582            |
| markdown   | paragraph                    | 23        | 122            |
| markdown   | list_item                    | 3         | 109            |
| markdown   | block_continuation           | 10        | 47             |
| python     | expression_statement         | 322       | 751            |
| python     | identifier                   | 50        | 120            |
| python     | string                       | 2         | 62             |
| python     | ERROR                        | 50        | 54             |
| python     | float                        | 44        | 48             |
| rst        | paragraph                    | 944       | 13232          |
| rst        | standalone_hyperlink         | 20        | 903            |
| rst        | ERROR                        | 1         | 19             |
| rst        | bullet_list                  | 2         | 3              |
| rst        | transition                   | 2         | 2              |
| ruby       | assignment                   | 28        | 150            |
| ruby       | call                         | 22        | 93             |
| ruby       | block_parameters             | 2         | 21             |
| ruby       | identifier                   | 2         | 21             |
| ruby       | in_clause                    | 2         | 21             |
| rust       | generic_type                 | 375       | 452            |
| rust       | type_parameters              | 219       | 297            |
| rust       | type_identifier              | 148       | 196            |
| rust       | attribute_item               | 110       | 142            |
| rust       | use_declaration              | 42        | 117            |
| sql        | ERROR                        | 2         | 12             |
| sql        | keyword_ignore               | 1         | 2              |
| sql        | keyword_overwrite            | 1         | 2              |
| sql        | keyword_as                   | 1         | 1              |
| sql        | keyword_filter               | 1         | 1              |
| toml       | bare_key                     | 2         | 82             |
| toml       | string                       | 2         | 82             |
| toml       | pair                         | 12        | 33             |
| typescript | pair                         | 474       | 15171          |
| typescript | expression_statement         | 374       | 1588           |
| typescript | lexical_declaration          | 244       | 1242           |
| typescript | export_statement             | 61        | 1032           |
| typescript | comment                      | 106       | 1016           |
| yaml       | document                     | 1         | 17             |
| yaml       | block_mapping_pair           | 3         | 8              |
| yaml       | flow_node                    | 1         | 5              |
