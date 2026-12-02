use crate::constants::AGENTS_FILENAME;
use crate::error::{CodexxError, Result};
use crate::file_io::{ensure_directory, io_err, write_json};
use crate::paths::app_home;
use crate::prompts::agents_path;
use crate::{auth_path, config_path};
use chrono::Local;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BackupMeta {
    pub(crate) id: String,
    pub(crate) action: String,
    pub(crate) created_at: String,
    pub(crate) codex_dir: String,
    pub(crate) config_path: String,
    pub(crate) auth_path: String,
    pub(crate) had_config: bool,
    pub(crate) had_auth: bool,
    #[serde(default)]
    pub(crate) agents_path: String,
    #[serde(default)]
    pub(crate) had_agents: bool,
    #[serde(default)]
    pub(crate) tracks_agents: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct BackupEntry {
    id: String,
    action: String,
    created_at: String,
    path: String,
    had_config: bool,
    had_auth: bool,
    had_agents: bool,
}

fn lexical_absolute_path(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| io_err(path, error))?
            .join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    Ok(normalized)
}

/// Resolves every existing ancestor while retaining a normalized suffix. This
/// compares missing CODEX_HOME targets without requiring the target to exist.
fn normalized_path_identity(path: &Path) -> Result<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|error| io_err(path, error))?
            .join(path)
    };
    for ancestor in absolute.ancestors() {
        match fs::canonicalize(ancestor) {
            Ok(canonical) => {
                let suffix = absolute
                    .strip_prefix(ancestor)
                    .expect("ancestor must be a path prefix");
                return lexical_absolute_path(&canonical.join(suffix));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(io_err(ancestor, error)),
        }
    }
    lexical_absolute_path(&absolute)
}

fn same_path_identity(left: &Path, right: &Path) -> Result<bool> {
    let left = normalized_path_identity(left)?;
    let right = normalized_path_identity(right)?;
    #[cfg(target_os = "windows")]
    {
        let left = left.to_string_lossy().replace('/', "\\");
        let right = right.to_string_lossy().replace('/', "\\");
        Ok(left.eq_ignore_ascii_case(&right))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Ok(left == right)
    }
}

pub(crate) fn validate_backup_codex_dir(meta: &BackupMeta, codex_dir: &Path) -> Result<()> {
    let recorded = meta.codex_dir.trim();
    if recorded.is_empty() {
        return Err(CodexxError::Config("备份元数据缺少 CODEX_HOME".to_string()));
    }
    if same_path_identity(Path::new(recorded), codex_dir)? {
        return Ok(());
    }
    Err(CodexxError::Config(format!(
        "备份属于其他 CODEX_HOME，拒绝恢复：备份为 {}，当前为 {}",
        Path::new(recorded).display(),
        codex_dir.display()
    )))
}

fn backup_root() -> Result<PathBuf> {
    Ok(app_home()?.join("backups"))
}

pub(crate) fn action_backup_root(codex_dir: &Path) -> Result<PathBuf> {
    #[cfg(test)]
    {
        Ok(codex_dir.join(".codexx-test-backups"))
    }
    #[cfg(not(test))]
    {
        let _ = codex_dir;
        backup_root()
    }
}

pub(crate) fn create_backup(codex_dir: &Path, action: &str) -> Result<Option<String>> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static BACKUP_COUNTER: AtomicU64 = AtomicU64::new(0);
    let cfg = config_path(codex_dir);
    let auth = auth_path(codex_dir);
    let agents = agents_path(codex_dir);
    let had_config = cfg.exists();
    let had_auth = auth.exists();
    let had_agents = agents.exists();

    let id = format!(
        "{}-{}-{}",
        Local::now().format("%Y%m%d-%H%M%S-%3f"),
        BACKUP_COUNTER.fetch_add(1, Ordering::Relaxed),
        action
    );
    let dir = action_backup_root(codex_dir)?.join(&id);
    ensure_directory(&dir)?;

    if had_config {
        fs::copy(&cfg, dir.join("config.toml")).map_err(|e| io_err(&cfg, e))?;
    }
    if had_auth {
        fs::copy(&auth, dir.join("auth.json")).map_err(|e| io_err(&auth, e))?;
    }
    if had_agents {
        fs::copy(&agents, dir.join(AGENTS_FILENAME)).map_err(|e| io_err(&agents, e))?;
    }

    let meta = BackupMeta {
        id: id.clone(),
        action: action.to_string(),
        created_at: Local::now().to_rfc3339(),
        codex_dir: codex_dir.display().to_string(),
        config_path: cfg.display().to_string(),
        auth_path: auth.display().to_string(),
        had_config,
        had_auth,
        agents_path: agents.display().to_string(),
        had_agents,
        tracks_agents: true,
    };
    write_json(
        &dir.join("meta.json"),
        &serde_json::to_value(meta).expect("meta serialize"),
    )?;
    // Retention runs after a successful backup and never fails it: a
    // cleanup failure must not report the backup itself as failed.
    if let Some(root) = dir.parent() {
        prune_backups_in(root);
    }
    Ok(Some(id))
}

/// Retention for Codex-X's own backups: keep the newest 20, drop anything
/// older than 30 days, and cap the total size at 50 MiB. Backups are tiny
/// (config + auth + AGENTS.md), so the count/age limits normally bind first.
pub(crate) const MAX_BACKUP_COUNT: usize = 20;
pub(crate) const MAX_BACKUP_AGE_DAYS: i64 = 30;
pub(crate) const MAX_BACKUP_TOTAL_BYTES: u64 = 50 * 1024 * 1024;

fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            total = total.saturating_add(dir_size_bytes(&entry.path()));
        } else if let Ok(metadata) = entry.metadata() {
            total = total.saturating_add(metadata.len());
        }
    }
    total
}

struct RetainedBackupCandidate {
    path: PathBuf,
    created_at: String,
    size_bytes: u64,
}

/// Prune Codex-X backups under `root` to the retention limits. Only
/// directories containing a readable Codex-X backup `meta.json` are ever
/// deleted, so unrelated user files (or directories without our metadata)
/// in the backups root are left untouched. All failures are swallowed:
/// pruning is best-effort housekeeping after a successful backup.
pub(crate) fn prune_backups_in(root: &Path) {
    prune_backups_with_limits(
        root,
        MAX_BACKUP_COUNT,
        chrono::Duration::days(MAX_BACKUP_AGE_DAYS),
        MAX_BACKUP_TOTAL_BYTES,
    );
}

fn prune_backups_with_limits(
    root: &Path,
    max_count: usize,
    max_age: chrono::Duration,
    max_total_bytes: u64,
) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut candidates: Vec<RetainedBackupCandidate> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        // The meta.json check is the ownership test: only directories
        // Codex-X itself created as backups carry a parseable BackupMeta.
        let Some(backup) = read_backup_entry(&path) else {
            continue;
        };
        let size_bytes = dir_size_bytes(&path);
        candidates.push(RetainedBackupCandidate {
            path,
            created_at: backup.created_at,
            size_bytes,
        });
    }
    // Newest first. created_at is RFC 3339, so lexicographic order matches
    // chronological order; the directory name (timestamp-prefixed id) breaks
    // ties deterministically.
    candidates.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| b.path.cmp(&a.path))
    });
    let now = Local::now();
    let mut retained_bytes = 0u64;
    for (index, candidate) in candidates.into_iter().enumerate() {
        let too_old = chrono::DateTime::parse_from_rfc3339(&candidate.created_at)
            .map(|parsed| now.signed_duration_since(parsed.with_timezone(&Local)) > max_age)
            .unwrap_or(false);
        let over_count = index >= max_count;
        // Always keep the newest backup even if a single backup alone
        // exceeds the size cap: deleting everything would remove the
        // backup that was just created.
        let over_size =
            index > 0 && retained_bytes.saturating_add(candidate.size_bytes) > max_total_bytes;
        if too_old || over_count || over_size {
            let _ = fs::remove_dir_all(&candidate.path);
        } else {
            retained_bytes = retained_bytes.saturating_add(candidate.size_bytes);
        }
    }
}

fn read_backup_entry(dir: &Path) -> Option<BackupEntry> {
    let meta_path = dir.join("meta.json");
    let text = fs::read_to_string(&meta_path).ok()?;
    let meta: BackupMeta = serde_json::from_str(&text).ok()?;
    Some(BackupEntry {
        id: meta.id,
        action: meta.action,
        created_at: meta.created_at,
        path: dir.display().to_string(),
        had_config: meta.had_config,
        had_auth: meta.had_auth,
        had_agents: meta.had_agents,
    })
}

pub(crate) fn backups() -> Result<Vec<BackupEntry>> {
    let root = backup_root()?;
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(&root).map_err(|e| io_err(&root, e))? {
        let entry = entry.map_err(|e| io_err(&root, e))?;
        let path = entry.path();
        if path.is_dir() {
            if let Some(backup) = read_backup_entry(&path) {
                entries.push(backup);
            }
        }
    }
    entries.sort_by(|a, b| b.created_at.cmp(&a.created_at));
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_root(name: &str) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "codex-x-backup-prune-{name}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create test root");
        path
    }

    fn make_backup(root: &Path, id: &str, created_at: chrono::DateTime<Local>) {
        let dir = root.join(id);
        fs::create_dir_all(&dir).expect("create backup dir");
        fs::write(dir.join("config.toml"), b"model = \"x\"\n").expect("seed backup file");
        let meta = BackupMeta {
            id: id.to_string(),
            action: "test".to_string(),
            created_at: created_at.to_rfc3339(),
            codex_dir: "/tmp/fixture-codex".to_string(),
            config_path: "/tmp/fixture-codex/config.toml".to_string(),
            auth_path: "/tmp/fixture-codex/auth.json".to_string(),
            had_config: true,
            had_auth: false,
            agents_path: String::new(),
            had_agents: false,
            tracks_agents: true,
        };
        fs::write(
            dir.join("meta.json"),
            serde_json::to_string_pretty(&meta).expect("serialize meta"),
        )
        .expect("write meta");
    }

    #[test]
    fn prune_keeps_newest_twenty_and_never_touches_unrelated_files() {
        let root = temp_root("count");
        let now = Local::now();
        for index in 0..22 {
            make_backup(
                &root,
                &format!("20261201-120000-{:03}-test", index),
                now - chrono::Duration::minutes(index as i64),
            );
        }
        // A directory without Codex-X backup metadata and a stray file must
        // survive even though the count limit is exceeded.
        fs::create_dir_all(root.join("user-notes")).expect("create user dir");
        fs::write(root.join("user-notes").join("keep.txt"), b"keep").expect("seed user file");
        fs::write(root.join("random.txt"), b"keep").expect("seed stray file");

        prune_backups_in(&root);

        let remaining: Vec<String> = fs::read_dir(&root)
            .expect("read root")
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            remaining
                .iter()
                .filter(|name| name.ends_with("-test"))
                .count(),
            20
        );
        assert!(remaining.contains(&"user-notes".to_string()));
        assert!(remaining.contains(&"random.txt".to_string()));
        // The two oldest backups (largest minute offsets) are gone.
        assert!(!root.join("20261201-120000-020-test").exists());
        assert!(!root.join("20261201-120000-021-test").exists());
        fs::remove_dir_all(root).expect("remove test root");
    }

    #[test]
    fn prune_drops_backups_older_than_thirty_days() {
        let root = temp_root("age");
        let now = Local::now();
        make_backup(
            &root,
            "20261101-120000-000-test",
            now - chrono::Duration::days(31),
        );
        make_backup(&root, "20261201-120000-000-test", now);

        prune_backups_in(&root);

        assert!(!root.join("20261101-120000-000-test").exists());
        assert!(root.join("20261201-120000-000-test").exists());
        fs::remove_dir_all(root).expect("remove test root");
    }

    #[test]
    fn prune_size_cap_keeps_the_newest_backup() {
        let root = temp_root("size");
        let now = Local::now();
        make_backup(&root, "20261201-120000-000-test", now);
        make_backup(&root, "20261201-120001-000-test", now);
        // 100-byte cap with two small backups: newest survives, older goes.
        prune_backups_with_limits(&root, 20, chrono::Duration::days(30), 100);

        assert!(root.join("20261201-120001-000-test").exists());
        assert!(!root.join("20261201-120000-000-test").exists());
        fs::remove_dir_all(root).expect("remove test root");
    }
}
