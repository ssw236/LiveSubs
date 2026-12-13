// LiveSubs.exe: download this one file and run it.
//
// It downloads the newest LiveSubs from GitHub into a folder you choose and sets everything up there:
// Python 3.12 if it's missing, the packages, the AI engine and models, and the shortcuts.
// Once LiveSubs is set up, running it again just opens LiveSubs, the way its shortcut does.
// (Updating is "Update LiveSubs.bat"; a folder from before that file existed is updated by running this in it.)
//
// Built by build.bat with the C# compiler that comes with Windows - nothing else is needed.
//
//   LiveSubs.exe                    opens LiveSubs if it's set up; otherwise asks where to install
//   LiveSubs.exe "D:\LiveSubs"      installs there without asking
//   LiveSubs.exe --setup-only       sets up the folder it is in, without downloading LiveSubs again
//   LiveSubs.exe --download-only    gets the files but doesn't set anything up
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography.X509Certificates;
using System.Threading;

[assembly: AssemblyTitle("LiveSubs setup")]
[assembly: AssemblyProduct("LiveSubs")]
[assembly: AssemblyDescription("Downloads and sets up LiveSubs")]
[assembly: AssemblyVersion("1.3.0.0")]

static class LiveSubsSetup
{
    // the newest release (made by .github/workflows/release.yml)
    const string Url = "https://github.com/ssw236/LiveSubs/releases/latest/download/LiveSubs.zip";
    const long NeededBytes = 15L * 1024 * 1024 * 1024;  // the AI models are about 14 GB

    // Python's official installer. 3.12.10 is the last Python 3.12 release with a Windows installer.
    const string PythonUrl = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe";
    const string PythonPage = "https://www.python.org/downloads/release/python-31210/";
    const string PythonSigner = "Python Software Foundation";

    class Stop : Exception  // a step failed and has already said why
    {
        public Stop(string why) : base(why) { }
    }

    [STAThread]
    static int Main(string[] args)
    {
        bool downloadOnly = false, setupOnly = false;
        string folder = null;
#if SELFTEST
        bool planOnly = false;
#endif
        foreach (string a in args)
        {
            if (a == "--download-only") downloadOnly = true;
            else if (a == "--setup-only") setupOnly = true;
#if SELFTEST
            else if (a == "--selftest") return SelfTest(args);
            else if (a == "--plan") planOnly = true;
#endif
            else if (!a.StartsWith("--")) folder = a;
        }
        string here = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        if (folder == null && !downloadOnly && !setupOnly)
        {
            // Already set up? Then there's nothing to install: open LiveSubs, the way its shortcut does.
            bool ownWindow = HideOwnWindow();  // (double-clicked: no black window flashing up first)
            string shortcut = InstalledShortcut(here);
#if SELFTEST
            if (planOnly)
            {
                Console.WriteLine(shortcut != null ? "open: " + shortcut : "set up");
                return 0;
            }
#endif
            if (shortcut != null && Open(shortcut))
            {
                Console.WriteLine(" Opening LiveSubs...");
                return 0;
            }
            if (ownWindow) ShowWindow(GetConsoleWindow(), 5);  // setup it is: its window is needed after all
        }
        try { Console.Title = "LiveSubs setup"; } catch { }
        Console.WriteLine();
        Console.WriteLine(" ===== LiveSubs setup =====");
        Console.WriteLine();
        try
        {
            if (folder == null && (setupOnly || File.Exists(Path.Combine(here, "livesubs.pyw"))))
            {
                folder = here;  // run from inside a LiveSubs folder: that's the one to update and set up
                if (!setupOnly)
                {
                    Console.WriteLine(" LiveSubs is already in this folder, so it will be updated here:");
                    Console.WriteLine("   " + folder);
                    Console.WriteLine();
                }
            }
            if (folder == null) folder = AskFolder();
            folder = Path.GetFullPath(folder.Trim().Trim('"'));
            Directory.CreateDirectory(folder);
            WarnIfLittleSpace(folder);

            if (setupOnly)
            {
                if (!File.Exists(Path.Combine(folder, "livesubs.pyw")))
                    throw new Stop("LiveSubs isn't in this folder yet:\n   " + folder + "\n Run LiveSubs.exe by itself to install it.");
            }
            else if (Directory.Exists(Path.Combine(folder, ".git")))
            {
                Console.WriteLine(" This folder is kept up to date with git, so its files were left as they are.");
                Console.WriteLine();
            }
            else
            {
                Console.WriteLine(" Downloading LiveSubs...");
                int n = Download(folder);
                Console.WriteLine("        " + n + " files put in " + folder);
                Console.WriteLine();
            }
            if (downloadOnly)
            {
                Console.WriteLine(" Done. Nothing was set up (--download-only).");
                return 0;
            }
            SetUp(folder);
            Console.WriteLine();
            Console.WriteLine(" ===== Done! =====");
            Console.WriteLine(" Open LiveSubs from the shortcut on your desktop, or by running LiveSubs.exe again.");
            Console.WriteLine();
            WaitForKey();
            return 0;
        }
        catch (Stop e)
        {
            return Fail(e.Message);
        }
        catch (WebException e)
        {
            return Fail("The download didn't work - check your internet connection and try again.\n  (" + e.Message + ")");
        }
        catch (UnauthorizedAccessException e)
        {
            return Fail("Windows didn't allow writing there - pick a different folder.\n  (" + e.Message + ")");
        }
        catch (IOException e)
        {
            return Fail("A file couldn't be written. If LiveSubs is open, close it and run this again.\n  (" + e.Message + ")");
        }
        catch (Exception e)
        {
            return Fail(e.Message);
        }
    }

    // ---------------------------------------------------------------- already set up: just open it

    // The LiveSubs shortcut to open instead of setting anything up, or null. Making the shortcuts is the
    // last step of setup, so a shortcut that still leads to a LiveSubs folder means setup finished there.
    // Run from inside a LiveSubs folder, only a shortcut to that folder counts (another copy gets set up).
    static string InstalledShortcut(string here)
    {
        bool inFolder = File.Exists(Path.Combine(here, "livesubs.pyw"));
        foreach (string dir in ShortcutFolders())
        {
            try
            {
                string shortcut = Path.Combine(dir, "LiveSubs.lnk");
                string program, script;
                if (!File.Exists(shortcut) || !ReadShortcut(shortcut, out program, out script)) continue;
                if (!File.Exists(program) || !File.Exists(script)) continue;  // Python or LiveSubs was removed
                if (!SpeechPackageWhole(program)) continue;                    // damaged: setup repairs it
                if (!string.Equals(Path.GetFileName(script), "livesubs.pyw", StringComparison.OrdinalIgnoreCase)) continue;
                string home = Path.GetDirectoryName(Path.GetFullPath(script));
                if (inFolder && !string.Equals(home.TrimEnd('\\'), Path.GetFullPath(here).TrimEnd('\\'),
                                               StringComparison.OrdinalIgnoreCase)) continue;
                // A folder from before "Update LiveSubs.bat" existed is updated by running this program
                if (!File.Exists(Path.Combine(home, "Update LiveSubs.bat"))) continue;
                return shortcut;
            }
            catch (Exception) { }
        }
        return null;
    }

    static string[] ShortcutFolders()
    {
#if SELFTEST
        string test = Environment.GetEnvironmentVariable("LIVESUBS_TEST_SHORTCUTS");  // the tests use their own
        if (test != null) return new[] { test };
#endif
        return new[]
        {
            Environment.GetFolderPath(Environment.SpecialFolder.Programs),          // Start menu
            Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
        };
    }

    // What a shortcut starts: the program, and the script it's given (LiveSubs' is: pythonw.exe "...\livesubs.pyw").
    static bool ReadShortcut(string shortcut, out string program, out string script)
    {
        program = script = null;
        Type type = Type.GetTypeFromProgID("WScript.Shell");
        if (type == null) return false;
        object shell = Activator.CreateInstance(type);
        try
        {
            object link = type.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell, new object[] { shortcut });
            try
            {
                program = (string)link.GetType().InvokeMember("TargetPath", BindingFlags.GetProperty, null, link, null);
                script = ((string)link.GetType().InvokeMember("Arguments", BindingFlags.GetProperty, null, link, null) ?? "")
                         .Trim().Trim('"');
            }
            finally
            {
                Marshal.ReleaseComObject(link);
            }
        }
        finally
        {
            Marshal.ReleaseComObject(shell);
        }
        return !string.IsNullOrEmpty(program) && script.Length > 0;
    }

    static bool Open(string shortcut)
    {
        try
        {
            ProcessStartInfo info = new ProcessStartInfo(shortcut);
            info.UseShellExecute = true;  // exactly what double-clicking the shortcut does
            Process.Start(info);
            return true;
        }
        catch (Exception)
        {
            return false;
        }
    }

    [DllImport("kernel32.dll")]
    static extern IntPtr GetConsoleWindow();

    [DllImport("kernel32.dll")]
    static extern uint GetConsoleProcessList(uint[] list, uint count);

    [DllImport("user32.dll")]
    static extern bool ShowWindow(IntPtr window, int how);

    // Hides this program's window if the window is its own (it was double-clicked, not run from a
    // command prompt or a .bat file). Returns whether it did.
    static bool HideOwnWindow()
    {
        try
        {
            if (GetConsoleProcessList(new uint[2], 2) != 1) return false;
            IntPtr window = GetConsoleWindow();
            if (window == IntPtr.Zero) return false;
            ShowWindow(window, 0);
            return true;
        }
        catch (Exception)
        {
            return false;
        }
    }

    // ---------------------------------------------------------------- where, and the download

    static string AskFolder()
    {
        string usual = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "LiveSubs");
        Console.WriteLine(" LiveSubs will be put in this folder (it needs about 14 GB):");
        Console.WriteLine("   " + usual);
        Console.WriteLine();
        Console.Write(" Press Enter to use it, or type a different folder and press Enter: ");
        string typed = Console.ReadLine();
        Console.WriteLine();
        return string.IsNullOrWhiteSpace(typed) ? usual : typed;
    }

    static void WarnIfLittleSpace(string folder)
    {
        try
        {
            if (Directory.Exists(Path.Combine(folder, "models"))) return;  // already installed: the models are there
            DriveInfo drive = new DriveInfo(Path.GetPathRoot(folder));
            if (drive.AvailableFreeSpace < NeededBytes)
            {
                Console.WriteLine(" Note: drive " + drive.Name + " has " + (drive.AvailableFreeSpace >> 30)
                                  + " GB free, and LiveSubs needs about 14 GB.");
                Console.WriteLine();
            }
        }
        catch { }
    }

    // Downloads the newest version and puts its files in the folder. Only files that are part of
    // LiveSubs itself are written: the AI models, settings and chat logs aren't in the download.
    static int Download(string folder)
    {
        string zip = Path.Combine(Path.GetTempPath(), "livesubs-setup.zip");
        string self = Assembly.GetExecutingAssembly().Location;
        string root = folder.TrimEnd('\\') + "\\";
        int count = 0;
        try
        {
            Fetch(Url, zip);
            using (ZipArchive archive = ZipFile.OpenRead(zip))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    // everything is inside one top folder ("LiveSubs/"): leave that off
                    int slash = entry.FullName.IndexOf('/');
                    string rel = slash < 0 ? "" : entry.FullName.Substring(slash + 1);
                    if (rel.Length == 0 || rel.EndsWith("/")) continue;
                    string dest = Path.GetFullPath(Path.Combine(folder, rel.Replace('/', '\\')));
                    if (!dest.StartsWith(root, StringComparison.OrdinalIgnoreCase)) continue;  // stay inside the folder
                    if (string.Equals(dest, self, StringComparison.OrdinalIgnoreCase)) continue;  // this program, running
                    Directory.CreateDirectory(Path.GetDirectoryName(dest));
                    entry.ExtractToFile(dest, true);
                    count++;
                }
            }
        }
        finally
        {
            try { File.Delete(zip); } catch { }
        }
        if (count == 0) throw new Stop("The download was empty - try again in a minute.");
        // setup used to be a separate file; this program does it now
        try { File.Delete(Path.Combine(folder, "Install LiveSubs.bat")); } catch { }
        return count;
    }

    static void Fetch(string url, string dest)
    {
        ServicePointManager.SecurityProtocol |= (SecurityProtocolType)3072;  // TLS 1.2
        using (WebClient web = new WebClient())
        {
            web.Headers.Add("User-Agent", "LiveSubs-setup");
            web.DownloadFile(url, dest);
        }
    }

    // ---------------------------------------------------------------- setting up

    static void SetUp(string folder)
    {
        Console.WriteLine(" [1/4] Finding Python 3.12...");
        string py = FindPython();
#if SELFTEST
        py = Environment.GetEnvironmentVariable("LIVESUBS_TEST_PYTHON") ?? py;  // the tests use a throwaway Python
#endif
        if (py == null) py = GetPython();
        if (py == null)
        {
            Console.WriteLine();
            Console.WriteLine(" Couldn't install Python 3.12 automatically.");
            Console.WriteLine(" Install it from the page that just opened: scroll to \"Files\", download the");
            Console.WriteLine(" \"Windows installer (64-bit)\", run it, and TICK \"Add python.exe to PATH\".");
            Console.WriteLine(" Then run LiveSubs.exe again.");
            try { Process.Start(PythonPage); } catch { }
            throw new Stop("Python 3.12 is needed first.");
        }
        Console.WriteLine("        Using " + py);

        Console.WriteLine();
        Console.WriteLine(" [2/4] Installing packages (can take a few minutes)...");
        // Not "--upgrade": packages that are new enough are left alone. Upgrading swapped the GPU build of
        // the speech package for the newest ordinary one on every run, to be swapped back two steps later,
        // and a setup closed in between left LiveSubs crashing as it started.
        if (Run(py, "-m pip install --disable-pip-version-check -q -r requirements.txt", folder) != 0)
            throw new Stop("The packages couldn't be installed - see the messages above for details.");
        bool gpuBuild = WhisperGpu(py, folder);
        if (!SpeechPackageWhole(py))
        {
            Console.WriteLine("        Repairing the speech package (an earlier setup was interrupted)...");
            Run(py, "-m pip uninstall -y --disable-pip-version-check -q sherpa-onnx sherpa-onnx-core", folder);
            if (Run(py, "-m pip install --disable-pip-version-check -q " + (gpuBuild ? SherpaGpu : "sherpa-onnx"), folder) != 0
                || !SpeechPackageWhole(py))
                throw new Stop("The speech package couldn't be repaired - see the messages above for details.");
        }

        Console.WriteLine();
        Console.WriteLine(" [3/4] Downloading and testing the AI engine and models...");
        Console.WriteLine("        (first time: about 14 GB, or 7 GB on graphics cards with 12 GB or less, which get");
        Console.WriteLine("         smaller AI models. If it gets interrupted, just run LiveSubs.exe again and it");
        Console.WriteLine("         carries on where it stopped.)");
        if (Run(py, "livesubs.pyw --prepare", folder) != 0)
            throw new Stop("Something went wrong - see the messages above for details.");

        Console.WriteLine();
        Console.WriteLine(" [4/4] Creating Desktop and Start menu shortcuts...");
        if (Run(py, "livesubs.pyw --install-shortcuts", folder) != 0)
            throw new Stop("The shortcuts couldn't be made - see the messages above for details.");
    }

    // A working Python 3.12, or null.
    static string FindPython()
    {
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string programs = Environment.GetEnvironmentVariable("ProgramW6432")
                          ?? Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string[] places =
        {
            // Python install manager location, then the classic python.org installer locations
            Path.Combine(local, @"Python\pythoncore-3.12-64\python.exe"),
            Path.Combine(local, @"Programs\Python\Python312\python.exe"),
            Path.Combine(programs, @"Python312\python.exe"),
            @"C:\Python312\python.exe",
        };
        foreach (string p in places)
            if (File.Exists(p) && IsPython312(p)) return p;
        // fall back to the py launcher if it exists
        string viaLauncher = Capture("py", "-3.12 -c \"import sys;print(sys.executable)\"");
        if (viaLauncher != null && File.Exists(viaLauncher) && IsPython312(viaLauncher)) return viaLauncher;
        return null;
    }

    static bool IsPython312(string python)
    {
        return Capture(python, "-c \"import sys; print(sys.version_info[0] * 100 + sys.version_info[1])\"") == "312";
    }

    // Downloads Python's official installer from python.org and installs it for this Windows user only,
    // so no admin rights are needed. Returns the new Python, or null if that didn't work.
    static string GetPython()
    {
        string installer = Path.Combine(Path.GetTempPath(), "livesubs-python-3.12.10-amd64.exe");
        try
        {
            Console.WriteLine("        Python 3.12 isn't installed - downloading it from python.org (26 MB)...");
            try
            {
                Fetch(PythonUrl, installer);
            }
            catch (Exception)
            {
                Console.WriteLine("        The download didn't work - check your internet connection.");
                return null;
            }
            // Only run it if it really is Python's installer, signed by the Python Software Foundation
            if (!SignedBy(installer, PythonSigner))
            {
                Console.WriteLine("        The downloaded installer couldn't be verified, so it wasn't run.");
                return null;
            }
            Console.WriteLine("        Installing Python 3.12 for your Windows user (no admin needed, about a minute)...");
            Run(installer, "/quiet InstallAllUsers=0 PrependPath=1 Include_launcher=0 Include_test=0 Include_doc=0 Shortcuts=0", null);
            string py = FindPython();
            if (py != null) Console.WriteLine("        Python 3.12 installed.");
            return py;
        }
        finally
        {
            try { File.Delete(installer); } catch { }
        }
    }

    // Optional: GPU libraries for the Whisper speech engines. The default setup doesn't need them: its
    // speech recognition already runs on the graphics card through the AI engine.
    // Returns whether the GPU build of the speech package is the one installed.
    static bool WhisperGpu(string py, string folder)
    {
        if (!OnPath("nvidia-smi.exe")) return false;
        if (Run(py, "-m pip show -q nvidia-cudnn-cu12", folder, true) != 0)
        {
            Console.WriteLine();
            Console.WriteLine(" Optional: GPU speed-up for the Whisper speech engines - 1.7 GB more.");
            Console.WriteLine(" Not needed for the default setup, which already uses your graphics card.");
            Console.Write("  Add it? Press Y or N: ");
            bool yes = AskYesNo(20, false);
            Console.WriteLine(yes ? "Y" : "N");
            if (!yes) return false;
        }
        Console.WriteLine("        Installing the GPU libraries for Whisper...");
        if (Run(py, "-m pip install --disable-pip-version-check -q nvidia-cublas-cu12 \"nvidia-cudnn-cu12==9.*\" "
                    + "nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 nvidia-curand-cu12", folder) != 0) return false;
        if (Run(py, "-m pip install --disable-pip-version-check -q " + SherpaGpu, folder) != 0)
        {
            Console.WriteLine("        (GPU version of the speech engine unavailable - SenseVoice will use the CPU)");
            return false;
        }
        return true;
    }

    const string SherpaGpu = "\"sherpa-onnx==2.0.1+cuda12.cudnn9\" -f https://k2-fsa.github.io/sherpa/onnx/cuda.html";

    // Is the speech package (sherpa-onnx) all there? A setup that was closed halfway through its packages
    // step can leave it without the engine library it needs, and LiveSubs then crashes as it starts.
    // python: python.exe or pythonw.exe. If the package can't be found where Python usually keeps it,
    // nothing is known to be wrong.
    static bool SpeechPackageWhole(string python)
    {
        try
        {
            string dir = Path.GetDirectoryName(Path.GetFullPath(python));
            foreach (string home in new[] { dir, Path.GetDirectoryName(dir) })  // (in a venv, Python is in Scripts)
            {
                string lib = Path.Combine(home, @"Lib\site-packages\sherpa_onnx\lib");
                if (Directory.Exists(lib)) return File.Exists(Path.Combine(lib, "onnxruntime.dll"));
            }
        }
        catch (Exception) { }
        return true;
    }

    // ---------------------------------------------------------------- helpers

    // Runs a program in this window and waits for it. Returns its exit code (-1 if it couldn't start).
    static int Run(string exe, string arguments, string folder, bool quiet = false)
    {
        try
        {
            ProcessStartInfo info = new ProcessStartInfo(exe, arguments);
            info.UseShellExecute = false;
            if (folder != null) info.WorkingDirectory = folder;
            if (quiet)
            {
                info.RedirectStandardOutput = true;
                info.RedirectStandardError = true;
            }
            using (Process p = Process.Start(info))
            {
                if (quiet)
                {
                    p.ErrorDataReceived += delegate { };
                    p.BeginErrorReadLine();
                    p.StandardOutput.ReadToEnd();
                }
                p.WaitForExit();
                return p.ExitCode;
            }
        }
        catch (Exception)
        {
            return -1;
        }
    }

    // What a program prints (first line, trimmed), or null if it couldn't run or failed.
    static string Capture(string exe, string arguments)
    {
        try
        {
            ProcessStartInfo info = new ProcessStartInfo(exe, arguments);
            info.UseShellExecute = false;
            info.RedirectStandardOutput = true;
            info.RedirectStandardError = true;
            info.CreateNoWindow = true;
            using (Process p = Process.Start(info))
            {
                p.ErrorDataReceived += delegate { };
                p.BeginErrorReadLine();
                string text = p.StandardOutput.ReadToEnd();
                p.WaitForExit();
                if (p.ExitCode != 0) return null;
                string[] lines = text.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                return lines.Length > 0 ? lines[0].Trim() : "";
            }
        }
        catch (Exception)
        {
            return null;
        }
    }

    static bool OnPath(string file)
    {
        foreach (string dir in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(';'))
        {
            try
            {
                if (dir.Trim().Length > 0 && File.Exists(Path.Combine(dir.Trim().Trim('"'), file))) return true;
            }
            catch { }
        }
        return false;
    }

    // Waits up to this many seconds for Y or N; no answer (or no keyboard) gives the usual choice.
    static bool AskYesNo(int seconds, bool usual)
    {
        try
        {
            if (Console.IsInputRedirected) return usual;
            DateTime until = DateTime.UtcNow.AddSeconds(seconds);
            while (DateTime.UtcNow < until)
            {
                if (Console.KeyAvailable)
                {
                    char key = char.ToUpperInvariant(Console.ReadKey(true).KeyChar);
                    if (key == 'Y') return true;
                    if (key == 'N') return false;
                }
                else Thread.Sleep(50);
            }
        }
        catch (InvalidOperationException) { }  // not a real keyboard
        return usual;
    }

    static void WaitForKey()
    {
        Console.Write(" Press any key to close.");
        try
        {
            if (Console.IsInputRedirected) Console.ReadLine();  // not a real keyboard: don't wait for one
            else Console.ReadKey(true);
        }
        catch (Exception) { }
        Console.WriteLine();
    }

    static int Fail(string why)
    {
        Console.WriteLine();
        Console.WriteLine(" " + why);
        Console.WriteLine();
        Console.WriteLine(" LiveSubs was not set up.");
        Console.WriteLine();
        WaitForKey();
        return 1;
    }

    // ---------------------------------------------------------------- checking a download's signature

    // Is this file signed, with a signature Windows accepts, by the named publisher?
    static bool SignedBy(string path, string publisher)
    {
        try
        {
            if (VerifySignature(path) != 0) return false;
            return X509Certificate.CreateFromSignedFile(path).Subject
                   .IndexOf(publisher, StringComparison.OrdinalIgnoreCase) >= 0;
        }
        catch (Exception)
        {
            return false;
        }
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct WINTRUST_FILE_INFO
    {
        public uint cbStruct;
        [MarshalAs(UnmanagedType.LPWStr)] public string pcwszFilePath;
        public IntPtr hFile;
        public IntPtr pgKnownSubject;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct WINTRUST_DATA
    {
        public uint cbStruct;
        public IntPtr pPolicyCallbackData;
        public IntPtr pSIPClientData;
        public uint dwUIChoice;
        public uint fdwRevocationChecks;
        public uint dwUnionChoice;
        public IntPtr pFile;
        public uint dwStateAction;
        public IntPtr hWVTStateData;
        public IntPtr pwszURLReference;
        public uint dwProvFlags;
        public uint dwUIContext;
        public IntPtr pSignatureSettings;
    }

    [DllImport("wintrust.dll", ExactSpelling = true, CharSet = CharSet.Unicode)]
    static extern int WinVerifyTrust(IntPtr hwnd, ref Guid action, ref WINTRUST_DATA data);

    // Windows' own check of a file's signature (the one behind a file's "Digital Signatures" tab):
    // 0 means signed, unaltered, and from a publisher Windows trusts.
    static int VerifySignature(string path)
    {
        Guid action = new Guid("00AAC56B-CD44-11d0-8CC2-00C04FC295EE");  // WINTRUST_ACTION_GENERIC_VERIFY_V2
        WINTRUST_FILE_INFO file = new WINTRUST_FILE_INFO();
        file.cbStruct = (uint)Marshal.SizeOf(typeof(WINTRUST_FILE_INFO));
        file.pcwszFilePath = path;
        IntPtr filePtr = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(WINTRUST_FILE_INFO)));
        try
        {
            Marshal.StructureToPtr(file, filePtr, false);
            WINTRUST_DATA data = new WINTRUST_DATA();
            data.cbStruct = (uint)Marshal.SizeOf(typeof(WINTRUST_DATA));
            data.dwUIChoice = 2;       // no windows
            data.fdwRevocationChecks = 0;
            data.dwUnionChoice = 1;    // a file
            data.pFile = filePtr;
            data.dwStateAction = 0;
            data.dwProvFlags = 0x10;   // no online revocation lookups
            return WinVerifyTrust(IntPtr.Zero, ref action, ref data);
        }
        finally
        {
            Marshal.DestroyStructure(filePtr, typeof(WINTRUST_FILE_INFO));
            Marshal.FreeHGlobal(filePtr);
        }
    }

#if SELFTEST
    // Built only by the tests (csc /define:SELFTEST): runs single steps so they can be checked.
    static int SelfTest(string[] args)
    {
        foreach (string a in args)
        {
            if (a.StartsWith("--signed="))
            {
                string path = a.Substring(9);
                Console.WriteLine("signature check " + VerifySignature(path).ToString("X8") + ", by the Python Software Foundation: "
                                  + SignedBy(path, PythonSigner) + "  <- " + Path.GetFileName(path));
            }
        }
        Console.WriteLine("Python found: " + FindPython());
        Console.WriteLine("nvidia-smi on PATH: " + OnPath("nvidia-smi.exe"));
        Console.WriteLine("not-a-program on PATH: " + OnPath("not-a-program.exe"));
        Console.WriteLine("version check on a non-Python program: " + IsPython312(Environment.GetEnvironmentVariable("ComSpec")));
        Console.Write("yes/no with no keyboard (2 s): ");
        Console.WriteLine(AskYesNo(2, false));
        return 0;
    }
#endif
}
