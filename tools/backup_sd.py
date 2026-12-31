"""Build and check a bootable Raspberry Pi SD image on an SMB share."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
from subprocess import CalledProcessError, PIPE, Popen, TimeoutExpired, run
from tempfile import NamedTemporaryFile, TemporaryDirectory

CREDENTIALS = Path("/etc/robohonk/backup-smb.credentials")
STATE = Path("/var/lib/robohonk-backup")
SHARE = "//192.168.1.196/HonkServer"
SHARE_FOLDER = "Backup/robopi"
IMAGE_NAME = re.compile(r"robopi-(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:Z|[+-]\d{4}))\.img")
COPY_PERCENT = re.compile(r"^\s*[\d,]+\s+(\d+)%")
ROOT_MOUNT = Path("/")
BOOT_MOUNT = Path("/boot/firmware")
SECTOR_SIZE = 512


def utc_now():
    return datetime.now(timezone.utc)


def backup_images(folder):
    images = []
    for entry in folder.iterdir():
        match = IMAGE_NAME.fullmatch(entry.name)
        if match and entry.is_file():
            try:
                started = datetime.strptime(match[1], "%Y-%m-%d_%H-%M-%S%z")
            except ValueError:
                continue
            images.append((started, entry.name))
    return [name for _, name in sorted(images, reverse=True)]


def write_state(filename, payload):
    destination = STATE / filename
    with NamedTemporaryFile(mode="w", dir=STATE, delete=False) as pending:
        temporary = Path(pending.name)
        try:
            json.dump(payload, pending)
            pending.flush()
            os.fchmod(pending.fileno(), 0o644)
            os.fsync(pending.fileno())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def output(*args):
    return run(args, check=True, text=True, stdout=PIPE).stdout.strip()


def credentials_ready():
    try:
        info = CREDENTIALS.stat()
    except OSError:
        return False
    return (info.st_uid == 0 and stat.S_IMODE(info.st_mode) == 0o600
            and stat.S_ISREG(info.st_mode) and info.st_size > 0)


def card_layout():
    root = Path(output("findmnt", "-n", "-o", "SOURCE", "--target", "/")).resolve()
    boot = Path(output("findmnt", "-n", "-o", "SOURCE", "--mountpoint", BOOT_MOUNT)).resolve()
    disk = Path("/dev") / output("lsblk", "-ndo", "PKNAME", root)
    table = json.loads(output("sfdisk", "--json", disk))["partitiontable"]
    partitions = table["partitions"]
    if (table["label"] != "dos" or table["sectorsize"] != SECTOR_SIZE or
            [Path(partition["node"]) for partition in partitions] != [boot, root] or
            output("blkid", "-s", "TYPE", "-o", "value", boot) != "vfat" or
            output("blkid", "-s", "TYPE", "-o", "value", root) != "ext4"):
        raise ValueError("Expected a Raspberry Pi SD card with a FAT boot partition and an ext4 root partition.")
    return disk, int(output("blockdev", "--getsize64", disk)), partitions


@contextmanager
def smb_mount(target):
    if not credentials_ready():
        raise ValueError("Add the NAS credentials to the root-owned credentials file with mode 600.")
    options = f"credentials={CREDENTIALS},nosuid,nodev,noexec"
    try:
        run(["mount", "-t", "cifs", SHARE, target, "-o", options], check=True, timeout=30)
    except TimeoutExpired as error:
        raise ValueError("The NAS did not respond to the mount request.") from error
    except CalledProcessError as error:
        raise ValueError("Could not mount the NAS. Check the share path and NAS credentials.") from error
    try:
        folder = target / SHARE_FOLDER
        if not folder.is_dir():
            raise ValueError(f"The NAS backup folder {SHARE_FOLDER} is missing or inaccessible.")
        yield folder
    finally:
        run(["umount", target], check=True)


@contextmanager
def loop_partition(image, partition):
    device = output("losetup", "--find", "--show", "--offset", str(partition["start"] * SECTOR_SIZE),
                    "--sizelimit", str(partition["size"] * SECTOR_SIZE), image)
    try:
        yield device
    finally:
        run(["losetup", "--detach", device], check=True)


@contextmanager
def mounted_filesystem(device, target, filesystem):
    run(["mount", "-t", filesystem, "-o", "nosuid,nodev,noexec", device, target], check=True)
    try:
        yield target
    finally:
        run(["umount", target], check=True)


def copy_root_with_progress(command, progress):
    message = "Copying the Pi filesystem…"
    progress(message)
    with Popen([*command[:1], "--no-inc-recursive", "--info=progress2", "--outbuf=N", *command[1:]],
               stdout=PIPE, text=True, env={**os.environ, "LC_ALL": "C"}) as rsync:
        last_percent = -1
        try:
            for line in rsync.stdout:
                # Text mode turns rsync's carriage returns into readable lines.
                match = COPY_PERCENT.match(line)
                if match:
                    percent = min(100, int(match[1]))
                    if percent > last_percent:
                        last_percent = percent
                        progress(message, percent)
                elif line.strip():
                    print(line.rstrip(), flush=True)
            result = rsync.wait()
        except BaseException:
            rsync.terminate()
            raise
        if result not in (0, 24):
            raise CalledProcessError(result, rsync.args)


def copy_files(disk, size, partitions, image, work, progress):
    if shutil.disk_usage(image.parent).free < size:
        raise ValueError("The NAS needs at least as much free space as the SD card's capacity.")
    with disk.open("rb") as source, image.open("xb") as destination:
        # Keep the MBR disk identifier and the exact partition offsets.
        destination.write(source.read(partitions[0]["start"] * SECTOR_SIZE))
        destination.truncate(size)

    target = work / "partition"
    target.mkdir()
    with loop_partition(image, partitions[1]) as root_device:
        root_uuid = output("blkid", "-s", "UUID", "-o", "value", partitions[1]["node"])
        run(["mkfs.ext4", "-q", "-U", root_uuid, root_device], check=True)
        with mounted_filesystem(root_device, target, "ext4"):
            copy_root = ["rsync", "-aHAXxS", "--numeric-ids", "--delete",
                         "--exclude=/etc/robohonk/backup-smb.credentials",
                         "--exclude=/var/lib/robohonk-backup/job.json",
                         "--exclude=/var/swap", "--exclude=/run/*",
                         os.path.join(ROOT_MOUNT, ""), f"{target}/"]
            copy_root_with_progress(copy_root, progress)
            progress("Updating files that changed during the copy…")
            run(copy_root, check=True)
        progress("Checking the Pi filesystem…")
        run(["e2fsck", "-fn", root_device], check=True)

    with loop_partition(image, partitions[0]) as boot_device:
        boot_uuid = output("blkid", "-s", "UUID", "-o", "value", partitions[0]["node"])
        run(["mkfs.vfat", "-F", "32", "-i", boot_uuid.replace("-", ""), boot_device], check=True)
        with mounted_filesystem(boot_device, target, "vfat"):
            progress("Copying the boot partition…")
            run(["rsync", "-rt", "--delete", "--modify-window=2", f"{BOOT_MOUNT}/", f"{target}/"], check=True)
        run(["fsck.vfat", "-n", boot_device], check=True)

    with image.open("r+b") as completed:
        os.fsync(completed.fileno())


def backup(progress):
    disk, size, partitions = card_layout()
    with TemporaryDirectory(prefix="image-", dir="/run/robohonk-backup") as directory:
        work = Path(directory)
        mountpoint = work / "nas"
        mountpoint.mkdir()
        progress("Connecting to the NAS…")
        with smb_mount(mountpoint) as target:
            name = utc_now().astimezone().strftime("robopi-%Y-%m-%d_%H-%M-%S%z.img")
            image = target / name
            partial = target / f".{name}.partial"
            if image.exists() or partial.exists():
                raise ValueError("A backup already exists for this timestamp. Try again.")
            try:
                copy_files(disk, size, partitions, partial, work, progress)
                progress("Publishing the verified image…")
                partial.rename(image)
            finally:
                partial.unlink(missing_ok=True)
            images = backup_images(target)
    write_state("last-success.json", dict(completed_at=utc_now().isoformat(),
                                         image=name, size_bytes=size, images=images))


def main():
    job = dict(started_at=utc_now().isoformat())

    def progress(message, percent=None):
        if percent is None:
            print(message, flush=True)
        write_state("job.json", dict(job, phase="running", message=message, percent=percent))

    def stop(_signal, _frame):
        raise InterruptedError("Backup interrupted.")

    signal.signal(signal.SIGTERM, stop)
    try:
        progress("Inspecting the SD card…")
        backup(progress)
    except (OSError, ValueError, CalledProcessError) as error:
        message = (str(error) if isinstance(error, (ValueError, InterruptedError))
                   else "Backup failed. See the robohonk-backup service log on the Pi.")
        write_state("job.json", dict(job, phase="error", message=message))
        raise
    else:
        write_state("job.json", dict(job, phase="complete", message="Backup complete."))


if __name__ == "__main__":
    main()
