// <GUI menuname="Export1H_AllPointsCSV_Batch" tooltip="Export 1H spectra as full-point CSVs"/>

// ---------- Low-level helper: export full 1D 1H spectrum to CSV ----------
// Returns true on success, false on failure.
function Export1H_AllPoints_FromSpec(spec, outPath)
{
    "use strict";

    if (!spec || !spec.isValid()) return false;
    if (spec.dimCount !== 1)      return false;
    if (spec.nucleus() !== "1H")  return false;   // 1D proton only

    var ppc = new NMRProcessing(spec.proc);
    ppc.setParameter("Binning.apply", true);
    ppc.setParameter("Binning.full", true);
    ppc.setParameter("Binning.Width", 0.0012);
    ppc.setParameter("Binning.Method", "Peak");
    spec.proc = ppc;
    spec.process();

    var nPoints = spec.count();        // number of original points
    if (nPoints < 2) return false;

    // ---- Axis calibration from Mnova ----
    // F0   : spectrometer frequency in MHz
    // SW   : spectral width in Hz
    // Fmin : lowest frequency in Hz
    var F0   = spec.frequency();       // MHz
    var SW   = spec.scaleWidth();      // Hz (positive)
    var Fmin = spec.hz();              // Hz (lowest frequency)
    var Fmax = Fmin + SW;              // Hz (highest frequency)

    // ---- Open output CSV ----
    var outFile = new File(outPath);
    if (!outFile.open(File.WriteOnly)) return false;

    var ts = new TextStream(outFile);
    ts.writeln("ppm,intensity");

    // Export ALL original points on the native acquisition grid
    for (var idx = 0; idx < nPoints; idx++) {
        // Map point index → frequency → ppm
        // freq(idx) = Fmax - idx * SW / nPoints
        var freqHz = Fmax - idx * SW / nPoints;
        var ppm    = freqHz / F0;
        var intensity = spec.real(idx);

        ts.writeln(ppm.toFixed(4) + "," + intensity);
    }

    outFile.close();
    return true;
}


// ---------- Helper: find first 1D 1H spectrum in the active document ----------
function FindFirst1H1D()
{
    "use strict";

    var win = mainWindow.activeWindow();
    if (!win) {
        return null;
    }

    var pCount = win.pageCount();
    var pi, i;

    for (pi = 0; pi < pCount; pi++) {
        var page = new Page(win.page(pi));
        var itemCount = page.itemCount();

        for (i = 0; i < itemCount; i++) {
            var item = page.item(i);

            var itemName = "undefined";
            try {
                itemName = item.name;
            } catch (e) {}

            if (itemName === "NMR Spectrum") {
                var sp = new NMRSpectrum(item);
                if (!sp.isValid() || sp.dimCount !== 1)
                    continue;

                var nuc = "";
                try {
                    nuc = sp.nucleus();
                } catch (e2) {
                    nuc = "";
                }

                if (nuc === "1H") {
                    // Try to make sure this spectrum/page is active for actions
                    try {
                        // Some Mnova builds support these; if not, they just fail silently.
                        win.setActivePage(pi);
                    } catch (e3) {}
                    try {
                        sp.select(); // or item.select() depending on build
                    } catch (e4) {}

                    return sp;
                }
            }
        }
    }

    return null;
}


// ---------- Batch export over many .mnova files ----------
function Export1H_AllPointsCSV_Batch()
{
    "use strict";

    // 1 Select input files
    var files = FileDialog.getOpenFileNames(
        "Mnova files (*.mnova)",
        "Select Mnova files to export 1H spectra",
        Dir.home()
    );

    if (!files || files.length === 0) {
        MessageBox.information("No files selected.", MessageBox.Ok);
        return;
    }

    // 2 Select output directory
    var outDir = FileDialog.getExistingDirectory(
        Dir.home(),
        "Select output directory for CSV files"
    );

    if (!outDir || outDir === "") {
        MessageBox.information("No output directory selected.", MessageBox.Ok);
        return;
    }

    outDir = Dir.convertSeparators(outDir);

    var exportedCount = 0;
    var skippedCount  = 0;

    for (var fi = 0; fi < files.length; fi++) {

        var inPath = files[fi];

        // Open document
        if (!serialization.open(inPath)) {
            skippedCount++;
            continue;
        }

        // Now this document is the active window
        var spec = FindFirst1H1D();
        mainWindow.doAction("nmrAutomaticPhaseCorrection");
        mainWindow.doAction("nmrFullAutoBaselineCorrection");

        // Build output filename
        var baseName = inPath;
        var slashPos = baseName.lastIndexOf("/");
        if (slashPos >= 0)
            baseName = baseName.substring(slashPos + 1);
        var dotPos = baseName.lastIndexOf(".");
        if (dotPos > 0)
            baseName = baseName.substring(0, dotPos);

        var outPath = outDir + "/" + baseName + ".csv";
        outPath = Dir.convertSeparators(outPath);

        if (spec && Export1H_AllPoints_FromSpec(spec, outPath)) {
            exportedCount++;
        } else {
            skippedCount++;
        }

        // Close this document window
        var win = mainWindow.activeWindow();
        if (win) {
            win.close();
        }
    }

    MessageBox.information(
        "Batch export finished.\nExported: " + exportedCount + "\nSkipped: " + skippedCount,
        MessageBox.Ok
    );
}
