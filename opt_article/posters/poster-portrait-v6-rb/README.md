# Постер OPT 2026, v6-rb

[PDF](poster-portrait-v6-rb.pdf) · [PNG-превью](../previews/poster-portrait-v6-rb.png)

Красно-синий вариант в формате A1 (594 × 841 мм). Данные графиков находятся в `assets/`.

| Цвет | Использование |
| --- | --- |
| `#252850` | Название, плашки, заголовки и полосы |
| `#C72C48` | Акценты и линии SignMuon и EF21-SignMuon |
| `#5D718B` | Линия EF21-MuonUSign и оттенок линейки над библиографией |
| `#F7E6ED` | Фоны шапки, блока Research question, выделенных строк таблицы и формулы гарантии |

```sh
make          # PDF
make preview  # PNG в ../previews/
make figures  # перерисовка графиков из локальных CSV
```

Основной файл LaTeX — `poster-portrait-v6-rb.tex`, компилятор — pdfLaTeX.
