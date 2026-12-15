# Build Chapter Summaries and Cheat Sheets (TeX -> PDF)
# Supports pdflatex (default on Overleaf / TeX Live), xelatex, or tectonic.

TEX_ENGINE := $(shell command -v pdflatex || command -v xelatex || command -v tectonic)
PDF_MERGER := $(shell command -v pdfunite || command -v gs)
TEX_SRCS   := $(wildcard ch*.tex)
PDFS       := $(TEX_SRCS:.tex=.pdf)
SUMMARY_PDFS := $(sort $(patsubst %.tex,%.pdf,$(wildcard ch*_summary.tex)))
CHEAT_PDFS   := $(sort $(patsubst %.tex,%.pdf,$(wildcard ch*_cheatsheet.tex)))
BOOKLETS     := dip-master-summaries-booklet.pdf dip-master-cheatsheets-booklet.pdf

.PHONY: all booklets ch01 ch02 ch03 ch04 ch05 ch06 ch07 ch08 ch09 ch10 ch11 ch12 zip clean help

all: $(PDFS)

ch01: ch01_summary.pdf ch01_cheatsheet.pdf

ch02: ch02_summary.pdf ch02_cheatsheet.pdf

ch03: ch03_summary.pdf ch03_cheatsheet.pdf

ch04: ch04_summary.pdf ch04_cheatsheet.pdf

ch05: ch05_summary.pdf ch05_cheatsheet.pdf

ch06: ch06_summary.pdf ch06_cheatsheet.pdf

ch07: ch07_summary.pdf ch07_cheatsheet.pdf

ch08: ch08_summary.pdf ch08_cheatsheet.pdf

ch09: ch09_summary.pdf ch09_cheatsheet.pdf

ch10: ch10_summary.pdf ch10_cheatsheet.pdf

ch11: ch11_summary.pdf ch11_cheatsheet.pdf

ch12: ch12_summary.pdf ch12_cheatsheet.pdf

booklets: $(BOOKLETS)

dip-master-summaries-booklet.pdf: master_summaries_cover.pdf $(SUMMARY_PDFS)
	@if [ -z "$(PDF_MERGER)" ]; then \
		echo "Error: Install poppler-utils (pdfunite) or ghostscript (gs) to merge printable booklets."; \
		exit 1; \
	fi
	@case "$(notdir $(PDF_MERGER))" in \
		pdfunite) "$(PDF_MERGER)" master_summaries_cover.pdf $(SUMMARY_PDFS) "$@" ;; \
		*) "$(PDF_MERGER)" -dBATCH -dNOPAUSE -q -sDEVICE=pdfwrite -sOutputFile="$@" master_summaries_cover.pdf $(SUMMARY_PDFS) ;; \
	esac
	@echo "Created $(CURDIR)/$@."

dip-master-cheatsheets-booklet.pdf: $(CHEAT_PDFS)
	@if [ -z "$(PDF_MERGER)" ]; then \
		echo "Error: Install poppler-utils (pdfunite) or ghostscript (gs) to merge printable booklets."; \
		exit 1; \
	fi
	@case "$(notdir $(PDF_MERGER))" in \
		pdfunite) "$(PDF_MERGER)" $(CHEAT_PDFS) "$@" ;; \
		*) "$(PDF_MERGER)" -dBATCH -dNOPAUSE -q -sDEVICE=pdfwrite -sOutputFile="$@" $(CHEAT_PDFS) ;; \
	esac
	@echo "Created $(CURDIR)/$@."

%.pdf: %.tex dip_study.sty
	@if [ -z "$(TEX_ENGINE)" ]; then \
		echo "Error: Install TeX Live (pdflatex), tectonic, or upload docs/latex/ + experiments/figures/ to Overleaf (make zip)."; \
		exit 1; \
	fi
	@case "$(notdir $(TEX_ENGINE))" in \
		tectonic) "$(TEX_ENGINE)" "$<" ;; \
		*) $(TEX_ENGINE) -interaction=nonstopmode "$<" && $(TEX_ENGINE) -interaction=nonstopmode "$<" ;; \
	esac

zip:
	@rm -f dip-latex-overleaf.zip
	@mkdir -p /tmp/dip_overleaf_stage/figures
	@cp *.tex dip_study.sty Makefile /tmp/dip_overleaf_stage/
	@cp ../../experiments/figures/*.png /tmp/dip_overleaf_stage/figures/ 2>/dev/null || true
	@(cd /tmp/dip_overleaf_stage && zip -r "$(CURDIR)/dip-latex-overleaf.zip" .)
	@rm -rf /tmp/dip_overleaf_stage
	@echo "Created $(CURDIR)/dip-latex-overleaf.zip (ready for Overleaf upload)."

clean:
	@rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz *.bbl *.blg *.pdf dip-latex-overleaf.zip

help:
	@echo "Targets:"
	@echo "  make all      - Compile every chXX_*.tex file into PDF"
	@echo "  make booklets - Merge printable master summaries & landscape cheat sheets booklets"
	@echo "  make ch01  - Compile Chapter 1 summary and cheat sheet"
	@echo "  make ch02  - Compile Chapter 2 summary and cheat sheet"
	@echo "  make ch03  - Compile Chapter 3 summary and cheat sheet"
	@echo "  make ch04  - Compile Chapter 4 summary and cheat sheet"
	@echo "  make ch05  - Compile Chapter 5 summary and cheat sheet"
	@echo "  make ch06  - Compile Chapter 6 summary and cheat sheet"
	@echo "  make ch07  - Compile Chapter 7 summary and cheat sheet"
	@echo "  make ch08  - Compile Chapter 8 summary and cheat sheet"
	@echo "  make ch09  - Compile Chapter 9 summary and cheat sheet"
	@echo "  make ch10  - Compile Chapter 10 summary and cheat sheet"
	@echo "  make ch11  - Compile Chapter 11 summary and cheat sheet"
	@echo "  make ch12  - Compile Chapter 12 summary and cheat sheet"
	@echo "  make zip   - Bundle docs/latex + experiments/figures into dip-latex-overleaf.zip for Overleaf"
	@echo "  make clean - Remove temporary LaTeX build files and PDFs"
