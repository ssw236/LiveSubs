// LiveSubs.exe: download this one file and run it.
//
// It downloads the newest LiveSubs from GitHub into a folder you choose, then runs the normal setup
// ("Install LiveSubs.bat") there, which installs Python if needed, the packages and the AI models,
// and makes the shortcuts. Run it again later and it updates LiveSubs in the same folder.
//
// Built by build.bat with the C# compiler that comes with Windows - nothing else is needed.
//
//   LiveSubs.exe                    asks where to install
//   LiveSubs.exe "D:\LiveSubs"      installs there without asking
//   LiveSubs.exe --download-only    gets the files but doesn't run setup
using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Reflection;

[assembly: AssemblyTitle("LiveSubs setup")]
[assembly: AssemblyProduct("LiveSubs")]
[assembly: AssemblyDescription("Downloads and sets up LiveSubs")]
[assembly: AssemblyVersion("1.0.0.0")]

static class LiveSubsSetup
{
    const string Url = "https://github.com/ssw236/LiveSubs/archive/refs/heads/main.zip";
    const long NeededBytes = 12L * 1024 * 1024 * 1024;  // the AI models are about 11 GB

    static int Main(string[] args)
    {
        try { Console.Title = "LiveSubs setup"; } catch { }
        Console.WriteLine();
        Console.WriteLine(" ===== LiveSubs setup =====");
        Console.WriteLine();
        bool downloadOnly = false;
        string folder = null;
        foreach (string a in args)
        {
            if (a == "--download-only") downloadOnly = true;
            else if (!a.StartsWith("--")) folder = a;
        }
        try
        {
            string here = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
            if (folder == null && File.Exists(Path.Combine(here, "livesubs.pyw")))
            {
                folder = here;  // run from inside a LiveSubs folder: update and set up that one
                Console.WriteLine(" LiveSubs is already in this folder, so it will be updated here:");
                Console.WriteLine("   " + folder);
            }
            if (folder == null) folder = AskFolder();
            folder = Path.GetFullPath(folder.Trim().Trim('"'));
            Directory.CreateDirectory(folder);
            WarnIfLittleSpace(folder);

            if (Directory.Exists(Path.Combine(folder, ".git")))
            {
                Console.WriteLine();
                Console.WriteLine(" This folder is kept up to date with git, so its files were left as they are.");
            }
            else
            {
                Console.WriteLine();
                Console.WriteLine(" Downloading LiveSubs...");
                int n = Download(folder);
                Console.WriteLine("        " + n + " files put in " + folder);
            }
            if (downloadOnly)
            {
                Console.WriteLine();
                Console.WriteLine(" Done. Setup was not run (--download-only).");
                return 0;
            }
            string bat = Path.Combine(folder, "Install LiveSubs.bat");
            if (!File.Exists(bat)) return Fail("\"Install LiveSubs.bat\" is missing from " + folder + ".");
            // the rest is the normal setup: it shows its own progress and waits for a key at the end
            ProcessStartInfo run = new ProcessStartInfo("cmd.exe", "/c \"\"" + bat + "\"\"");
            run.UseShellExecute = false;
            run.WorkingDirectory = folder;
            using (Process p = Process.Start(run))
            {
                p.WaitForExit();
                return p.ExitCode;
            }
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

    static string AskFolder()
    {
        string usual = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "LiveSubs");
        Console.WriteLine(" LiveSubs will be put in this folder (it needs about 11 GB):");
        Console.WriteLine("   " + usual);
        Console.WriteLine();
        Console.Write(" Press Enter to use it, or type a different folder and press Enter: ");
        string typed = Console.ReadLine();
        return string.IsNullOrWhiteSpace(typed) ? usual : typed;
    }

    static void WarnIfLittleSpace(string folder)
    {
        try
        {
            if (File.Exists(Path.Combine(folder, "livesubs.pyw"))) return;  // already installed: models are there
            DriveInfo drive = new DriveInfo(Path.GetPathRoot(folder));
            if (drive.AvailableFreeSpace < NeededBytes)
            {
                Console.WriteLine();
                Console.WriteLine(" Note: drive " + drive.Name + " has " + (drive.AvailableFreeSpace >> 30)
                                  + " GB free, and LiveSubs needs about 11 GB.");
            }
        }
        catch { }
    }

    // Downloads the newest version and puts its files in the folder. Only files that are part of
    // LiveSubs itself are written: the AI models, settings and chat logs aren't in the download.
    static int Download(string folder)
    {
        ServicePointManager.SecurityProtocol |= (SecurityProtocolType)3072;  // TLS 1.2
        string zip = Path.Combine(Path.GetTempPath(), "livesubs-setup.zip");
        string self = Assembly.GetExecutingAssembly().Location;
        string root = folder.TrimEnd('\\') + "\\";
        int count = 0;
        try
        {
            using (WebClient web = new WebClient())
            {
                web.Headers.Add("User-Agent", "LiveSubs-setup");
                web.DownloadFile(Url, zip);
            }
            using (ZipArchive archive = ZipFile.OpenRead(zip))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    // everything is inside one top folder ("LiveSubs-main/"): leave that off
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
        if (count == 0) throw new InvalidDataException("The download was empty - try again in a minute.");
        return count;
    }

    static int Fail(string why)
    {
        Console.WriteLine();
        Console.WriteLine(" " + why);
        Console.WriteLine();
        Console.WriteLine(" LiveSubs was not set up.");
        Console.WriteLine();
        Console.Write(" Press Enter to close.");
        try { Console.ReadLine(); } catch { }
        return 1;
    }
}
