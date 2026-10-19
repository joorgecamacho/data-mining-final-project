# Makefile to compile the 3-page IEEE Conference Paper
TARGET = main

all: $(TARGET).pdf

$(TARGET).pdf: $(TARGET).tex references.bib IEEEtran.cls fig1_hematological_timeline.pdf fig2_changepoint_phases.pdf fig3_lineage_dynamics_anomalies.pdf
	pdflatex $(TARGET)
	bibtex $(TARGET)
	pdflatex $(TARGET)
	pdflatex $(TARGET)

clean:
	rm -f *.aux *.bbl *.blg *.log *.out $(TARGET).pdf

.PHONY: all clean
