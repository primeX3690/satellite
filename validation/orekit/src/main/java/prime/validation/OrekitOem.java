package prime.validation;

import java.io.File;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.util.List;
import java.util.Locale;

import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.orekit.data.DataContext;
import org.orekit.data.DirectoryCrawler;
import org.orekit.frames.FramesFactory;
import org.orekit.propagation.analytical.tle.TLE;
import org.orekit.propagation.analytical.tle.TLEPropagator;
import org.orekit.time.AbsoluteDate;
import org.orekit.time.TimeScalesFactory;
import org.orekit.utils.PVCoordinates;

/**
 * Reference ephemerides for orbital-prime validation.
 *
 * usage: mvn -q exec:java -Dexec.args="OREKIT_DATA constellation.tle out_dir hours step_s count"
 *
 * Reads the TLE catalogue produced by `python -m validation.export_ours`, propagates each satellite with Orekit's TLEPropagator
 * (SGP4/SDP4) and writes a CCSDS-OEM-style KVN file in TEME, the same frame and epoch (2026-01-01T00:00:00 UTC) our files use.
 * OREKIT_DATA must contain orekit-data (leap seconds, EOP, ...): https://gitlab.orekit.org/orekit/orekit-data
 *
 * NOTE: not compiled or executed in the environment this repository was generated in (no Maven/JDK compiler/network there);
 * API names follow Orekit 12.x.  Compile errors on other versions are expected to be trivial renames.
 */
public final class OrekitOem {
    public static void main(String[] a) throws Exception {
        DataContext.getDefault().getDataProvidersManager().addProvider(new DirectoryCrawler(new File(a[0])));
        List<String> lines = Files.readAllLines(new File(a[1]).toPath());
        File out = new File(a[2]); out.mkdirs();
        double hours = Double.parseDouble(a[3]), step = Double.parseDouble(a[4]);
        int count = Integer.parseInt(a[5]);
        AbsoluteDate epoch = new AbsoluteDate(2026, 1, 1, 0, 0, 0.0, TimeScalesFactory.getUTC());
        int done = 0;
        for (int i = 0; i + 2 < lines.size() && done < count; ) {
            String name = lines.get(i).trim();                       // 3-line TLE sets: name, line1, line2
            TLE tle = new TLE(lines.get(i + 1), lines.get(i + 2));
            i += 3; done++;
            TLEPropagator p = TLEPropagator.selectExtrapolator(tle);
            try (PrintWriter w = new PrintWriter(new File(out, name + ".oem"), "UTF-8")) {
                w.println("CCSDS_OEM_VERS = 2.0");
                w.println("CREATION_DATE = 2026-01-01T00:00:00");
                w.println("ORIGINATOR = OREKIT");
                w.println();
                w.println("META_START");
                w.println("OBJECT_NAME = " + name);
                w.println("OBJECT_ID = 2026-001A");
                w.println("CENTER_NAME = EARTH");
                w.println("REF_FRAME = TEME");
                w.println("TIME_SYSTEM = UTC");
                w.println("START_TIME = 2026-01-01T00:00:00.000");
                w.println(String.format(Locale.ROOT, "STOP_TIME = %s", fmt(epoch.shiftedBy(hours * 3600.0))));
                w.println("INTERPOLATION = LAGRANGE");
                w.println("INTERPOLATION_DEGREE = 7");
                w.println("META_STOP");
                w.println();
                for (double t = 0; t <= hours * 3600.0 + 1e-9; t += step) {
                    AbsoluteDate d = epoch.shiftedBy(t);
                    PVCoordinates pv = p.getPVCoordinates(d, FramesFactory.getTEME());
                    Vector3D r = pv.getPosition(), v = pv.getVelocity();
                    w.println(String.format(Locale.ROOT, "%s %.6f %.6f %.6f %.9f %.9f %.9f", fmt(d),
                            r.getX() / 1e3, r.getY() / 1e3, r.getZ() / 1e3, v.getX() / 1e3, v.getY() / 1e3, v.getZ() / 1e3));
                }
            }
        }
    }

    private static String fmt(AbsoluteDate d) {
        return d.toString(TimeScalesFactory.getUTC()).substring(0, 23);       // yyyy-MM-ddTHH:mm:ss.SSS
    }
}
