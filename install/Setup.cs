using System;
using System.IO;
using System.IO.Compression;
using System.Windows.Forms;
using System.Security.Cryptography;
using System.Diagnostics;
using System.Reflection;
using System.Threading.Tasks;
using System.Text.RegularExpressions;
using System.Runtime.InteropServices;
using System.Text;
using System.Collections.Generic;
using System.Linq;

[assembly: AssemblyCompany("Small Lizard Studio")]
[assembly: AssemblyProduct("스크린닷")]
[assembly: AssemblyTitle("스크린닷 설치")]
[assembly: AssemblyFileVersion("@VERSION@.0")]

class Setup {
    const string version="@VERSION@", expected="@SHA256@";
    static bool PlainPath(string dir){
        for(var d=new DirectoryInfo(dir);d!=null;d=d.Parent)
            if(!d.Exists||!Ordinary(d.FullName))return false;
        return true;
    }
    static bool Managed(string link,string root){
        if(!File.Exists(link))return false;
        dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic s=shell.CreateShortcut(link);
        string target=s.TargetPath;
        if(String.IsNullOrEmpty(target))return false;
        string dir=Path.GetDirectoryName(target);
        if(String.IsNullOrEmpty(dir))return false;
        dir=Path.GetDirectoryName(dir);
        if(String.IsNullOrEmpty(dir))return false;
        return String.Equals(Path.GetDirectoryName(dir),root,StringComparison.OrdinalIgnoreCase)
            && String.Equals(target,Path.Combine(dir,@"runtime\pythonw.exe"),StringComparison.OrdinalIgnoreCase)
            && ((string)s.Arguments).IndexOf(Path.Combine(dir,"lens.py"),StringComparison.OrdinalIgnoreCase)>=0;
    }
    const string marker="ScreenDot.install", pending=".screendot-updating";
    static string SystemRoot(){
        string programs=Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        if(String.IsNullOrEmpty(programs)||!Path.IsPathRooted(programs))throw new IOException("Windows의 Program Files 위치를 확인하세요.");
        return Path.Combine(programs,"ScreenDot");
    }
    static bool SamePath(string a,string b){
        return String.Equals(Path.GetFullPath(a),Path.GetFullPath(b),StringComparison.OrdinalIgnoreCase);
    }
    static bool HasInterrupted(string root){
        return Directory.Exists(root)&&Directory.GetDirectories(root,"*"+pending).Length>0;
    }
    static string PreferredRoot(string local,string menu){
        string legacy=Path.Combine(local,"Programs","ScreenDot");
        string selected=SelectedRoot(legacy,menu);
        Version prior;
        if(Candidates(selected,out prior).Count>0||HasInterrupted(selected))return selected;
        if(!SamePath(selected,legacy)&&(Candidates(legacy,out prior).Count>0||HasInterrupted(legacy)))return legacy;
        return SystemRoot();
    }
    static string SelectedRoot(string standard,string menu){
        foreach(string dir in LinkedSlots(menu))return Path.GetDirectoryName(dir);
        return standard;
    }
    static IEnumerable<string> LinkedSlots(string menu){
        if(!Directory.Exists(menu))yield break;
        dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        string[] links=Directory.GetFiles(menu,"스크린닷*.lnk");
        Array.Sort(links,(a,b)=>a.Length!=b.Length?a.Length.CompareTo(b.Length):StringComparer.OrdinalIgnoreCase.Compare(a,b));
        foreach(string link in links){
            if(!Regex.IsMatch(Path.GetFileName(link),@"^스크린닷( \(\d+\))?\.lnk$"))continue;
            string target=(string)shell.CreateShortcut(link).TargetPath;
            if(String.IsNullOrEmpty(target)||!target.EndsWith(@"\runtime\pythonw.exe",StringComparison.OrdinalIgnoreCase))continue;
            string dir=Path.GetDirectoryName(Path.GetDirectoryName(target));
            if(!Slot(Path.GetFileName(dir)))continue;
            string parent=Path.GetDirectoryName(dir);
            if(Path.GetFileName(parent)!="ScreenDot"||!Managed(link,parent))continue;
            Version v;
            if(Candidates(parent,out v).Contains(dir,StringComparer.OrdinalIgnoreCase))yield return dir;
        }
    }
    static string NewFolder(string root){
        string dir=Path.Combine(root,"Current");
        if(Directory.Exists(dir)||File.Exists(dir)||Directory.Exists(dir+pending))
            dir+="-"+Guid.NewGuid().ToString("N").Substring(0,6);
        return dir;
    }
    static bool Ordinary(string path){
        return (File.GetAttributes(path)&FileAttributes.ReparsePoint)==0;
    }
    static Version AppVersion(string dir){
        if(!Directory.Exists(dir)||!Ordinary(dir))return null;
        foreach(string item in new[]{@"runtime",@"runtime\pythonw.exe",@"runtime\python.exe","lens.py","screendot.ico",@"runtime\installed.txt",@"install\model_sizes.json"}){
            string path=Path.Combine(dir,item);
            if(!(item=="runtime"?Directory.Exists(path):File.Exists(path))||!Ordinary(path))return null;
        }
        foreach(string line in File.ReadLines(Path.Combine(dir,"lens.py"))){
            Match m=Regex.Match(line,@"^VERSION\s*=\s*['""](\d+\.\d+\.\d+)['""]\s*$");
            Version v;
            if(m.Success && Version.TryParse(m.Groups[1].Value,out v))return v;
        }
        return null;
    }
    static bool Slot(string name){
        return Regex.IsMatch(name,@"\A(Current|[0-9]+\.[0-9]+\.[0-9]+)(-[0-9a-f]{6})?\z");
    }
    // A directory timestamp says nothing about which installation the user opens.
    static List<string> Candidates(string root,out Version found){
        found=null;
        var best=new List<string>();
        if(!Directory.Exists(root))return best;
        if(!PlainPath(root))throw new IOException("설치 폴더가 다른 위치에 연결돼 있습니다. 설치 위치를 확인하세요.");
        foreach(string source in Directory.GetDirectories(root)){
            string dir=source;
            if(source.EndsWith(pending,StringComparison.Ordinal)){
                dir=source.Substring(0,source.Length-pending.Length);
                if(Directory.Exists(dir))continue;
            }
            string name=Path.GetFileName(dir);
            if(!Slot(name))continue;
            Version v=AppVersion(source);
            if(v==null)continue;
            // Only a marked ScreenDot installation is eligible for replacement.
            string stamp=Path.Combine(source,marker);
            bool managed=File.Exists(stamp)&&Ordinary(stamp)&&File.ReadAllText(stamp)=="ScreenDot "+v;
            if(!managed)continue;
            if(found==null||v>found){best.Clear();found=v;}
            if(v==found)best.Add(dir);
        }
        best.Sort(StringComparer.OrdinalIgnoreCase);
        return best;
    }
    static string Suggested(List<string> choices,string menu){
        if(choices.Count<2)return choices.Count==1?choices[0]:null;
        string match=null;
        foreach(string dir in LinkedSlots(menu)){
            if(!choices.Contains(dir,StringComparer.OrdinalIgnoreCase))continue;
            if(match!=null&&!SamePath(match,dir))return null;
            match=dir;
        }
        return match;
    }
    static string ConfirmSlot(List<string> choices,string selected){
        if(selected!=null){
            if(choices.Contains(selected,StringComparer.OrdinalIgnoreCase))return selected;
            throw new IOException("기존 설치 위치가 바뀌었습니다. 설치 프로그램을 다시 열어 주세요.");
        }
        if(choices.Count>1)throw new IOException("같은 버전이 여러 곳에 있습니다. 업데이트할 폴더를 선택하세요.");
        return choices.Count==0?null:choices[0];
    }
    static string Previous(string root,Version v){
        return Path.Combine(root,"previous-"+v+"-"+Guid.NewGuid().ToString("N").Substring(0,8));
    }
    static void Recover(string root){
        foreach(string old in Directory.GetDirectories(root,"*"+pending)){
            string name=Path.GetFileName(old);
            if(!name.EndsWith(pending,StringComparison.Ordinal))continue;
            string slot=name.Substring(0,name.Length-pending.Length);
            if(!Slot(slot))continue;
            string dir=Path.Combine(root,slot);
            Version v=AppVersion(old);
            Version live=AppVersion(dir);
            string stamp=Path.Combine(dir,marker);
            if(v==null || !File.Exists(Path.Combine(old,marker)) || !Ordinary(Path.Combine(old,marker)) || File.ReadAllText(Path.Combine(old,marker))!="ScreenDot "+v ||
                File.Exists(dir) || (Directory.Exists(dir)&&(live==null||!File.Exists(stamp)||!Ordinary(stamp)||File.ReadAllText(stamp)!="ScreenDot "+live)))
                throw new IOException("중단된 설치의 복구 폴더를 확인하세요. 기존 파일은 유지했습니다.\n"+old);
            Directory.Move(old,Directory.Exists(dir)?Previous(root,v):dir);
        }
    }
    const long MB=1024L*1024, reserve=16*MB;
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode)]
    static extern bool GetDiskFreeSpaceEx(string directory,out ulong available,out ulong total,out ulong free);
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode)]
    static extern bool GetDiskFreeSpace(string root,out uint sectors,out uint bytes,out uint unused,out uint count);
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode)]
    static extern bool GetVolumePathName(string path,StringBuilder volume,uint capacity);

    static int longest, deepest;
    static readonly Lazy<long[]> lengths=new Lazy<long[]>(()=>{
        using(Stream stream=Assembly.GetExecutingAssembly().GetManifestResourceStream("Payload")){
            if(stream==null)throw new InvalidDataException();
            using(var zip=new ZipArchive(stream,ZipArchiveMode.Read)){
                if(zip.Entries.Count==0)throw new InvalidDataException();
                var sizes=new long[zip.Entries.Count];
                for(int i=0;i<sizes.Length;i++){
                    var file=zip.Entries[i];
                    string relative=file.FullName.Substring(file.FullName.IndexOf('/')+1);
                    longest=Math.Max(longest,relative.Length);
                    deepest=Math.Max(deepest,relative.LastIndexOf('/'));
                    sizes[i]=file.Length;
                }
                return sizes;
            }
        }
    });
    static long RequiredBytes(long unit){
        // The stage becomes the installed directory by rename. Existing
        // versions stay on disk, so never count their size as free.
        checked{
            long bytes=reserve+2*MB; // local MSVC alias used by the pinned NumPy wheel
            foreach(long n in lengths.Value)bytes+=(n+unit-1)/unit*unit;
            return (bytes+MB-1)/MB*MB;
        }
    }
    static string Capacity(ulong bytes){
        if(bytes<1024UL*1024*1024)return (bytes/MB).ToString("N0")+" MB";
        return (Math.Floor(bytes/(1024d*MB)*100)/100).ToString("N2")+" GB";
    }
    class Space {
        public string volume;
        public ulong total,available,needed;
        public string Summary(){
            string drive=volume.TrimEnd('\\');
            if(drive.Length>18)drive="선택한 위치";
            return drive+"   사용 가능 "+Capacity(available)+"   /   전체 "+Capacity(total);
        }
        public string Shortage(){
            if(available>=needed)return "";
            return ((needed-available+MB-1)/MB).ToString("N0")+" MB 부족합니다. 공간 확보 후 다시 확인하세요.";
        }
    }
    static Space ReadSpace(string target){
        // Leave room for staging, interrupted updates and retained copies.
        var entries=lengths.Value;
        int prefix=Path.GetFullPath(target).TrimEnd('\\').Length+2+
            Math.Max(("previous-"+version+"-00000000").Length,("Current-000000"+pending).Length);
        if(prefix+longest>=260 || prefix+deepest>=248)throw new PathTooLongException();
        var dir=new DirectoryInfo(target);
        while(dir!=null&&!dir.Exists)dir=dir.Parent;
        ulong remaining,total,free;
        if(dir==null||!GetDiskFreeSpaceEx(dir.FullName.TrimEnd('\\')+"\\",out remaining,out total,out free)||total==0)
            throw new IOException("저장 공간을 확인할 수 없습니다. 드라이브 연결과 권한을 확인하세요.");
        var mount=new StringBuilder(1024);
        string volume=GetVolumePathName(dir.FullName,mount,(uint)mount.Capacity)?mount.ToString():dir.Root.FullName;
        uint sectors,bytes,unused,count;
        long unit=GetDiskFreeSpace(volume,out sectors,out bytes,out unused,out count)&&sectors!=0&&bytes!=0
            ?checked((long)sectors*bytes):4096L;
        return new Space{volume=volume,available=remaining,total=total,needed=(ulong)RequiredBytes(unit)};
    }
    static void RequireSpace(string path){
        var space=ReadSpace(path);
        if(space.available<space.needed)throw new IOException(space.Shortage(),unchecked((int)0x80070070));
    }
    static string ComputerSpace(){
        var text=new StringBuilder();
        foreach(var disk in DriveInfo.GetDrives()){
            if(disk.DriveType!=DriveType.Fixed && disk.DriveType!=DriveType.Removable)continue;
            try{
                if(!disk.IsReady)continue;
                var space=ReadSpace(disk.Name);
                text.AppendLine(space.Summary());
            }catch(IOException){text.AppendLine(disk.Name+"   확인할 수 없음");}
            catch(UnauthorizedAccessException){text.AppendLine(disk.Name+"   접근 권한 없음");}
        }
        return text.Length>0?text.ToString():"확인 가능한 드라이브가 없습니다.";
    }
    static bool HasRuntime(){
        foreach(string stem in new[]{"vcruntime140","vcruntime140_1","msvcp140","msvcp140_1","msvcp140_2"}){
            string path=Path.Combine(Environment.SystemDirectory,stem+".dll");
            if(!File.Exists(path))return false;
            var file=FileVersionInfo.GetVersionInfo(path);
            if(file.FileMajorPart<14 || (file.FileMajorPart==14 && file.FileMinorPart<40))return false;
        }
        return true;
    }
    static void Extract(string stage){
        using (Stream payload=Assembly.GetExecutingAssembly().GetManifestResourceStream("Payload"))
        using (SHA256 hash=SHA256.Create()) {
            string actual=BitConverter.ToString(hash.ComputeHash(payload)).Replace("-","").ToLowerInvariant();
            if(actual!=expected)throw new InvalidDataException("파일 확인에 실패했습니다. 설치 파일을 다시 받으세요.");
            payload.Position=0;
            using (ZipArchive zip=new ZipArchive(payload,ZipArchiveMode.Read)){
                foreach(ZipArchiveEntry file in zip.Entries){
                    string prefix="ScreenDot-"+version+"-Windows-x64/";
                    if(!file.FullName.StartsWith(prefix,StringComparison.Ordinal))throw new InvalidDataException();
                    string dest=Path.GetFullPath(Path.Combine(stage,file.FullName.Substring(prefix.Length)));
                    if(!dest.StartsWith(stage+Path.DirectorySeparatorChar,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException();
                    Directory.CreateDirectory(Path.GetDirectoryName(dest));
                    file.ExtractToFile(dest);
                }
            }
        }
        if(!HasRuntime())throw new IOException("Microsoft Visual C++ x64를 먼저 설치해 주세요.");
        File.Copy(Path.Combine(Environment.SystemDirectory,"msvcp140.dll"),
            Path.Combine(stage,@"runtime\packages\numpy.libs\msvcp140-263139962577ecda4cd9469ca360a746.dll"));
        if(AppVersion(stage)!=new Version(version))throw new InvalidDataException("새 프로그램 버전을 확인하지 못했습니다.");
        File.WriteAllText(Path.Combine(stage,marker),"ScreenDot "+version);
    }
    static string InstallAt(string root,string menu,string desktop,bool createDesktop,string fresh,string update){
        string dir=InstallFiles(root,fresh,update);
        UpdateLinks(root,menu,desktop,createDesktop,dir);
        return dir;
    }
    static string InstallFiles(string root,string fresh,string update){
        if(fresh!=null){
            root=Path.GetDirectoryName(fresh);
            if(!Slot(Path.GetFileName(fresh))||Path.GetFileName(root)!="ScreenDot")
                throw new IOException("새 설치 위치를 확인하세요.");
            for(var p=Directory.GetParent(root);p!=null;p=p.Parent)
                if(File.Exists(Path.Combine(p.FullName,marker)))
                    throw new IOException("기존 프로그램 폴더 바깥의 위치를 선택하세요.");
        }
        RequireSpace(root);
        Directory.CreateDirectory(root);
        if(!PlainPath(root))throw new IOException("설치 폴더 위치를 확인하세요.");
        using(var gate=new FileStream(Path.Combine(root,".setup.lock"),FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None)){
            if(fresh==null)Recover(root);
            Version prior;
            var choices=Candidates(root,out prior);
            string dir=null;
            if(prior!=null && prior>new Version(version))throw new IOException("더 최신 버전이 설치되어 있습니다. 기존 설치를 유지했습니다.");
            if(fresh!=null){
                if(Directory.Exists(fresh)||File.Exists(fresh)||Directory.Exists(fresh+pending))
                    throw new IOException("선택한 새 위치가 이미 사용 중입니다. 다른 폴더를 선택하세요.");
                dir=fresh;prior=null;
            }else{
                dir=ConfirmSlot(choices,update);
                if(dir==null)dir=NewFolder(root);
            }
            if(prior!=null){
                foreach(string exe in new[]{"pythonw.exe","python.exe"}){
                    try{using(File.Open(Path.Combine(dir,"runtime",exe),FileMode.Open,FileAccess.ReadWrite,FileShare.None)){}}
                    catch(IOException){throw new IOException("실행 중인 스크린닷을 닫고 다시 시도하세요. 기존 설치를 유지했습니다.");}
                }
            }
            string stage=Path.Combine(root,"new-"+Guid.NewGuid().ToString("N").Substring(0,8));
            if(Directory.Exists(stage))throw new IOException("임시 폴더가 사용 중입니다. 다시 시도하세요.");
            Directory.CreateDirectory(stage);
            try{
                Extract(stage);
                if(prior!=null){
                    Version latest;
                    ConfirmSlot(Candidates(root,out latest),dir);
                    if(latest!=prior||AppVersion(dir)!=prior)throw new IOException("설치 준비 중 기존 버전이 바뀌었습니다. 다시 시도하세요.");
                    Directory.Move(dir,dir+pending);
                }
                try{Directory.Move(stage,dir);}
                catch{
                    if(prior!=null&&!Directory.Exists(dir))Directory.Move(dir+pending,dir);
                    throw;
                }
                if(prior!=null){
                    string keep=Previous(root,prior);
                    Directory.Move(dir+pending,keep);
                }
            }finally{
                if(Directory.Exists(stage)&&Ordinary(stage))try{Directory.Delete(stage,true);}catch(IOException){}
            }
            return dir;
        }
    }
    // The elevated worker can only write the bundled files into a ScreenDot slot
    // under the OS program directory. Never pass it profile or shortcut paths.
    static bool Administrator(){
        using(var id=System.Security.Principal.WindowsIdentity.GetCurrent())
            return new System.Security.Principal.WindowsPrincipal(id).IsInRole(System.Security.Principal.WindowsBuiltInRole.Administrator);
    }
    static int SystemInstall(string[] args){
        if(args.Length!=3||!Administrator())return 2;
        try{
            string root=SystemRoot(),mode=args[1],slot=args[2];
            if(mode=="recover"){
                if(slot!="pending"||!HasInterrupted(root))return 3;
                InstallFiles(root,null,null);
            }else{
                if(!Slot(slot))return 2;
                string target=Path.Combine(root,slot);
                if(mode=="new"&&slot.StartsWith("Current",StringComparison.Ordinal))InstallFiles(root,target,null);
                else if(mode=="update"){
                    InstallFiles(root,null,target);
                }
                else return 2;
            }
            return 0;
        }catch(UnauthorizedAccessException){return 4;}
        catch(InvalidDataException){return 5;}
        catch(IOException ex){
            if((ex.HResult&65535)==112)return 6;
            if(ex.Message.StartsWith("실행 중인"))return 7;
            return 3;
        }catch(Exception){return 8;}
    }
    static string InstallForUser(string root,string menu,string desktop,bool createDesktop,string fresh,string update){
        string destination=fresh==null?root:Path.GetDirectoryName(fresh);
        RequireSpace(destination);
        if(!SamePath(destination,SystemRoot()))
            return InstallAt(root,menu,desktop,createDesktop,fresh,update);
        string slot=fresh??update;
        if(slot!=null&&(!Slot(Path.GetFileName(slot))||!SamePath(Path.GetDirectoryName(slot),destination)))
            throw new IOException("선택한 설치 위치를 다시 확인하세요.");
        string mode=fresh!=null?"new":update!=null?"update":"recover";
        string[] args={"--program-files",mode,slot==null?"pending":Path.GetFileName(slot)};
        int result;
        if(Administrator())result=SystemInstall(args);
        else{
            var info=new ProcessStartInfo(Assembly.GetExecutingAssembly().Location,String.Join(" ",args)){
                UseShellExecute=true,Verb="runas",WorkingDirectory=Environment.SystemDirectory};
            try{
                using(var worker=Process.Start(info)){worker.WaitForExit();result=worker.ExitCode;}
            }catch(System.ComponentModel.Win32Exception ex){
                if(ex.NativeErrorCode==1223)throw new OperationCanceledException();
                throw;
            }
        }
        if(result==4)throw new IOException("Program Files에 쓸 수 없습니다. 권한을 확인하거나 다른 위치를 선택하세요.");
        if(result==5)throw new IOException("설치 파일 확인에 실패했습니다. 설치 파일을 다시 받으세요.");
        if(result==6)throw new IOException("설치 디스크의 여유 공간이 부족합니다.");
        if(result==7)throw new IOException("실행 중인 스크린닷을 닫고 다시 시도하세요.");
        if(result!=0)throw new IOException("설치가 완료되지 않았습니다. 스크린닷을 닫고 기존 설치 위치와 버전을 다시 확인하세요.");
        Version installed;
        string dir=slot??ConfirmSlot(Candidates(destination,out installed),null);
        if(dir==null||AppVersion(dir)!=new Version(version)||!File.Exists(Path.Combine(dir,marker)))
            throw new IOException("설치된 프로그램을 확인하지 못했습니다. 바로 가기는 변경하지 않았습니다.");
        UpdateLinks(root,menu,desktop,createDesktop,dir);
        return dir;
    }
    static void UpdateLinks(string root,string menu,string desktop,bool createDesktop,string dir){
        Directory.CreateDirectory(menu);
        Shortcut(menu,dir,root);
        if(!String.IsNullOrEmpty(desktop)){
            string link=Path.Combine(desktop,"스크린닷.lnk");
            if(createDesktop||Managed(link,root))Shortcut(desktop,dir,root);
        }
    }
    static void Shortcut(string folder,string dir,string oldRoot){
        Directory.CreateDirectory(folder);
        dynamic shell=Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        string title="스크린닷";
        string link=Path.Combine(folder,title+".lnk");
        for(int i=2;File.Exists(link)&&!Managed(link,oldRoot)&&!Managed(link,Path.GetDirectoryName(dir));i++)
            link=Path.Combine(folder,title+" ("+i+").lnk");
        dynamic s=shell.CreateShortcut(link);
        string target=Path.Combine(dir,@"runtime\pythonw.exe");
        s.TargetPath=target;
        s.Arguments="-B -X utf8 \""+Path.Combine(dir,"lens.py")+"\"";
        s.WorkingDirectory=dir;s.Description="스크린닷 화면 번역기";s.IconLocation=Path.Combine(dir,"screendot.ico")+",0";s.Save();
        if(!File.Exists(link) || !File.Exists(target) || !String.Equals((string)shell.CreateShortcut(link).TargetPath,target,StringComparison.OrdinalIgnoreCase))throw new IOException("시작 메뉴 바로 가기를 확인하세요.");
    }
    static int Verify(){
        string test=Path.Combine(Path.GetTempPath(),"시험-"+Guid.NewGuid().ToString("N").Substring(0,12));
        try{
            string menu=Path.Combine(test,"시작 메뉴");
            string desk=Path.Combine(test,"바탕 화면");
            string root=Path.Combine(test,"이전 경로","ScreenDot");
            string fresh=NewFolder(root);
            string dir=InstallAt(root,menu,desk,true,fresh,null);
            Version prior;
            if(!SamePath(dir,fresh)||!Managed(Path.Combine(menu,"스크린닷.lnk"),root)
               ||!Managed(Path.Combine(desk,"스크린닷.lnk"),root)
               ||!SamePath(PreferredRoot(test,menu),root))return 10;
            string unknown=Directory.CreateDirectory(Path.Combine(root,"Current-abcdef")).FullName;
            File.WriteAllText(Path.Combine(unknown,"user.txt"),"safe");
            string sentinel=Path.Combine(dir,"user.txt");
            File.WriteAllText(sentinel,"keep");
            try{ReadSpace(Path.Combine(root,new string('x',160)));return 19;}catch(PathTooLongException){}
            try{InstallFiles(root,Path.Combine(dir,"ScreenDot","Current"),null);return 20;}catch(IOException){}
            using(var busy=File.Open(Path.Combine(dir,"runtime","pythonw.exe"),FileMode.Open,FileAccess.Read,FileShare.None)){
                try{InstallFiles(root,null,dir);return 21;}catch(IOException){}
            }
            if(!File.Exists(sentinel)||HasInterrupted(root))return 22;
            var p=new ProcessStartInfo(Path.Combine(dir,@"runtime\python.exe"));
            p.WorkingDirectory=dir;p.UseShellExecute=false;p.CreateNoWindow=true;
            p.EnvironmentVariables.Clear();
            foreach(string key in new[]{"SystemRoot","WINDIR","TEMP","TMP"})p.EnvironmentVariables[key]=Environment.GetEnvironmentVariable(key);
            p.EnvironmentVariables["PATH"]=Environment.SystemDirectory;
            foreach(string key in new[]{"LOCALAPPDATA","APPDATA","USERPROFILE"})p.EnvironmentVariables[key]=Path.Combine(test,"가상 계정");
            p.EnvironmentVariables["QT_QPA_PLATFORM"]="offscreen";
            p.Arguments="-B -X utf8 -c \"import screen_paths as s, lens, model_store as m, pc_setup, api_meter, vision; from unittest.mock import patch; "+
                "assert s.INSTALLED and m.ROOT==s.profile(s.LOCAL)/'LocalAI' and api_meter.DB.parent==s.profile(s.LOCAL); "+
                "a=lens.app(); patch.object(lens.C.windll.user32,'RegisterHotKey',return_value=False).start(); "+
                "patch.object(lens,'QSettings',return_value=lens.QSettings(str(s.LOCAL/'test.ini'),lens.QSettings.IniFormat)).start(); "+
                "w=lens.Lens(); w.show(); a.processEvents(); d=pc_setup.Manager(w,'light'); assert d.missing and d.go.isEnabled(); d.close(); w.close()\"";
            using(Process child=Process.Start(p)){
                if(!child.WaitForExit(45000)||child.ExitCode!=0)return 11;
            }
            // Simulate an interrupted older build. Only the version and stamp
            // are changed, never any files outside the isolated test root.
            string script=Path.Combine(dir,"lens.py");
            File.WriteAllText(script,File.ReadAllText(script).Replace("VERSION='"+version+"'","VERSION='0.0.1'"));
            File.WriteAllText(Path.Combine(dir,marker),"ScreenDot 0.0.1");
            Directory.Move(dir,dir+pending);
            if(!HasInterrupted(root)||Candidates(root,out prior).Count!=1||prior!=new Version(0,0,1))return 12;
            InstallAt(root,menu,desk,true,null,dir);
            if(AppVersion(dir)!=new Version(version)||HasInterrupted(root))return 13;
            string[] copies=Directory.GetDirectories(root,"previous-0.0.1-*");
            if(copies.Length!=1||File.ReadAllText(Path.Combine(copies[0],"user.txt"))!="keep")return 14;
            if(File.ReadAllText(Path.Combine(unknown,"user.txt"))!="safe")return 15;
            string second=InstallAt(root,menu,desk,true,NewFolder(root),null);
            var choices=Candidates(root,out prior);
            if(choices.Count!=2||!SamePath(Suggested(choices,menu),second))return 16;
            try{ConfirmSlot(choices,null);return 17;}catch(IOException){}
            try{InstallFiles(root,null,unknown);return 18;}catch(IOException){}
            string newer=Path.Combine(second,"lens.py");
            File.WriteAllText(newer,File.ReadAllText(newer).Replace("VERSION='"+version+"'","VERSION='999.0.0'"));
            File.WriteAllText(Path.Combine(second,marker),"ScreenDot 999.0.0");
            try{InstallFiles(root,null,second);return 23;}catch(IOException){}
            if(AppVersion(second)!=new Version("999.0.0"))return 24;
            return 0;
        }catch(Exception ex){Console.Error.WriteLine(ex.ToString());return 5;}
        finally{try{if(Directory.Exists(test)&&PlainPath(test))Directory.Delete(test,true);}catch(IOException){}}
    }
    [STAThread] static int Main(string[] args){
        if(args.Length>0&&args[0]=="--program-files")return SystemInstall(args);
        if(args.Length==1 && args[0]=="--verify")return Verify();
        if(args.Length!=0)return 2;
        Application.EnableVisualStyles();
        if(!HasRuntime()){
            if(MessageBox.Show("Microsoft Visual C++ v14 x64 최신 실행 파일이 필요합니다.\nMicrosoft 다운로드를 열까요? 설치 후 스크린닷 설치를 다시 실행하세요.",
                "실행 환경 확인",MessageBoxButtons.YesNo,MessageBoxIcon.Information)==DialogResult.Yes){
                try{Process.Start(new ProcessStartInfo("https://aka.ms/vc14/vc_redist.x64.exe"){UseShellExecute=true});}
                catch{MessageBox.Show("https://aka.ms/vc14/vc_redist.x64.exe");}
            }
            return 1;
        }
        var w=new Form{Icon=System.Drawing.Icon.ExtractAssociatedIcon(Application.ExecutablePath),Text="스크린닷 "+version+" 설치",ClientSize=new System.Drawing.Size(500,448),StartPosition=FormStartPosition.CenterScreen,MaximizeBox=false,FormBorderStyle=FormBorderStyle.FixedDialog};
        string local=Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string menu=Environment.GetFolderPath(Environment.SpecialFolder.Programs);
        string desktopDir=Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
        string root,fresh;
        string active=null;
        List<string> choices;
        Version prior=null;
        bool interrupted=false;
        try{
            root=PreferredRoot(local,menu);
            fresh=NewFolder(SystemRoot());
            choices=Candidates(root,out prior);
            active=Suggested(choices,menu);
            interrupted=HasInterrupted(root);
        }catch(Exception ex){MessageBox.Show("설치 위치를 확인하지 못했습니다.\n"+ex.Message);return 1;}
        bool found=choices.Count>0||interrupted;
        if(prior!=null&&prior>new Version(version)){
            MessageBox.Show("더 최신 버전("+prior+")이 설치되어 있어 기존 설치를 유지합니다.");return 0;
        }
        var label=new Label{Left=22,Top=16,Width=460,Height=44,Text="Small Lizard Studio    /    Qt, PySide6, Shiboken (LGPL v3)\n필요한 번역 결과를 저장하고 스크린닷을 닫은 뒤 진행하세요."};
        var reuse=new RadioButton{Left=22,Top=66,Width=300,Text=interrupted?"중단된 설치 복구 후 업데이트":"기존 폴더에 "+(prior==new Version(version)?"다시 설치":"업데이트")+"  ("+prior+")",Checked=found,Enabled=found,Visible=found};
        var other=new RadioButton{Left=found?320:22,Top=66,Width=160,Text="새 폴더에 설치",Checked=!found};
        var location=new TextBox{Left=22,Top=99,Width=355,Height=62,ReadOnly=true,Multiline=true,
            WordWrap=true,ScrollBars=ScrollBars.Vertical,AccessibleName="전체 설치 경로"};
        var browse=new Button{Left=387,Top=96,Width=90,Height=28,Text="위치 선택"};
        var storage=new Panel{Left=22,Top=174,Width=456,Height=88,BackColor=System.Drawing.SystemColors.Window};
        var required=new Label{Left=10,Top=11,Width=335,Height=20,Font=new System.Drawing.Font(w.Font,System.Drawing.FontStyle.Bold)};
        var capacity=new Label{Left=10,Top=36,Width=335,Height=20};
        var status=new Label{Left=10,Top=60,Width=340,Height=24};
        var drives=new Button{Left=359,Top=9,Width=88,Height=30,Text="내 PC 용량"};
        var reload=new Button{Left=359,Top=47,Width=88,Height=30,Text="다시 확인"};
        storage.Controls.AddRange(new Control[]{required,capacity,status,drives,reload});
        var note=new Label{Left=22,Top=272,Width=460,Height=48};
        bool hasLink=Managed(Path.Combine(desktopDir,"스크린닷.lnk"),root);
        var desktop=new CheckBox{Left=22,Top=320,Width=450,Text=hasLink?"기존 설치판의 바탕 화면 바로 가기를 갱신합니다.":"바탕 화면에 바로 가기 만들기",Enabled=!hasLink};
        var launch=new CheckBox{Left=22,Top=348,Width=450,Text="설치 후 스크린닷 열기",Checked=true};
        var perUser=new Button{Left=22,Top=390,Width=238,Height=36,Text="내 계정에만 설치 / 관리자 권한 불필요"};
        var button=new Button{Left=350,Top=390,Width=126,Height=36};
        bool multiple=choices.Count>1;
        var slots=new ComboBox{Left=140,Top=172,Width=338,DropDownStyle=ComboBoxStyle.DropDownList,
            AccessibleName="업데이트할 기존 폴더"};
        if(multiple){
            w.Height+=38;
            foreach(Control c in new Control[]{storage,note,desktop,launch,button,perUser})c.Top+=38;
            w.Controls.Add(new Label{Text="기존 폴더 선택",Left=22,Top=176,Width=114});
            slots.Items.Add("업데이트할 폴더를 선택하세요");
            foreach(string dir in choices)
                slots.Items.Add(Path.GetFileName(dir)+(active!=null&&SamePath(active,dir)?"  (시작 메뉴)":""));
            slots.SelectedIndex=active==null?0:choices.FindIndex(x=>SamePath(x,active))+1;
            w.Controls.Add(slots);
        }
        Action checkSpace=()=>{
            button.Enabled=false;
            status.ForeColor=System.Drawing.Color.Firebrick;
            required.Text="설치 공간 확인 필요";
            capacity.Text="";
            try{
                var space=ReadSpace(other.Checked?Path.GetDirectoryName(fresh):root);
                required.Text=String.Format("설치에 필요한 공간   {0:N0} MB   (여유 {1} MB 포함)",space.needed/MB,reserve/MB);
                capacity.Text=space.Summary();
                status.Text=space.Shortage();
                if(!other.Checked&&multiple&&active==null){
                    status.Text="기존 폴더를 선택한 후 경로를 확인하세요.";
                }else if(space.available>=space.needed){
                    status.ForeColor=System.Drawing.Color.DarkGreen;
                    status.Text="설치 가능   /   설치 후 약 "+Capacity(space.available-space.needed+reserve)+" 남음";
                    button.Enabled=true;
                }
            }catch(PathTooLongException){status.Text="설치 경로가 너무 깁니다. 더 짧은 위치를 선택하세요.";}
            catch(InvalidDataException){status.Text="설치 파일을 확인할 수 없습니다. 다시 받아 주세요.";}
            catch(IOException){status.Text="드라이브 연결과 권한을 확인한 후 다시 확인하세요.";}
            catch(UnauthorizedAccessException){status.Text="이 위치에 접근할 수 없습니다. 다른 위치를 선택하세요.";}
        };
        reload.Click+=(sender,e)=>checkSpace();
        drives.Click+=(sender,e)=>{
            try{MessageBox.Show(w,ComputerSpace(),"내 PC 저장 공간",MessageBoxButtons.OK,MessageBoxIcon.Information);}
            catch(IOException){MessageBox.Show(w,"드라이브 연결을 확인하세요.");}
            checkSpace();
        };
        Action refresh=()=>{
            bool makeNew=other.Checked;
            slots.Enabled=!makeNew;
            location.Text=makeNew?fresh:active??root;
            location.Select(0,0);location.ScrollToCaret();
            browse.Enabled=makeNew;
            bool system=SamePath(makeNew?Path.GetDirectoryName(fresh):root,SystemRoot());
            note.Text=(makeNew?"표시된 새 폴더에 설치합니다.":"기존 폴더를 사용하고 이전 버전을 보관합니다.")+
                (system?" 관리자 승인이 필요합니다.":"")+"\nPC 모델은 별도입니다. 같은 Windows 계정의 설치형 모델과 설정은 유지됩니다.";
            button.Text=makeNew?"설치":interrupted?"복구 및 설치":prior==new Version(version)?"다시 설치":"업데이트";
            checkSpace();
        };
        slots.SelectedIndexChanged+=(sender,e)=>{
            active=slots.SelectedIndex>0?choices[slots.SelectedIndex-1]:null;
            refresh();
        };
        other.CheckedChanged+=(sender,e)=>refresh();
        perUser.Click+=(sender,e)=>{
            fresh=NewFolder(Path.Combine(local,"Programs","ScreenDot"));
            other.Checked=true;
            refresh();
        };
        browse.Click+=(sender,e)=>{
            using(var pick=new FolderBrowserDialog{Description="새 스크린닷 폴더를 만들 상위 위치를 선택하세요."}){
                if(pick.ShowDialog(w)!=DialogResult.OK)return;
                string selected=pick.SelectedPath;
                if(choices.Any(path=>(selected+"\\").StartsWith(path+"\\",StringComparison.OrdinalIgnoreCase))){
                    MessageBox.Show("기존 프로그램 폴더 바깥의 위치를 선택하세요.");return;
                }
                fresh=NewFolder(Path.GetFileName(selected)=="ScreenDot"?selected:Path.Combine(selected,"ScreenDot"));
                refresh();
            }
        };
        w.Controls.AddRange(new Control[]{label,reuse,other,location,browse,storage,note,desktop,launch,button,perUser});
        refresh();
        w.FormClosing+=(sender,e)=>{if(!launch.Enabled)e.Cancel=true;};
        button.Click+=async (sender,e)=>{
            checkSpace();
            if(!button.Enabled)return;
            bool make=desktop.Checked;
            string target=other.Checked?fresh:null;
            string update=other.Checked?null:active;
            slots.Enabled=perUser.Enabled=false;
            storage.Enabled=button.Enabled=desktop.Enabled=launch.Enabled=reuse.Enabled=other.Enabled=browse.Enabled=false;
            label.Text="설치 파일을 확인하고 있습니다. 잠시 기다려 주세요.";
            try{
                string dir=await Task.Run(()=>InstallForUser(root,menu,desktopDir,make,target,update));
                if(launch.Checked){
                    var start=new ProcessStartInfo(Path.Combine(dir,@"runtime\pythonw.exe"),"-B -X utf8 \""+Path.Combine(dir,"lens.py")+"\""){WorkingDirectory=dir,UseShellExecute=false};
                    Process.Start(start);
                }
                else MessageBox.Show("설치했습니다. 시작 메뉴에서 스크린닷을 여세요.");
                launch.Enabled=true;w.Close();
            }catch(Exception ex){
                if(ex is OperationCanceledException)
                    label.Text="관리자 승인을 취소했습니다. 다시 시도하거나 ‘위치 선택’에서 쓰기 가능한 폴더를 선택하세요.";
                else{
                    label.Text="설치 또는 실행을 마치지 못했습니다. 설치 경로와 여유 공간을 확인하세요.";
                    MessageBox.Show(ex is PathTooLongException?"설치 경로가 너무 깁니다. 더 짧은 위치를 선택하세요.":ex.Message);
                }
                perUser.Enabled=storage.Enabled=launch.Enabled=other.Enabled=true;reuse.Enabled=found;refresh();
                desktop.Enabled=!hasLink;
            }
        };
        Application.Run(w);return 0;
    }
}
