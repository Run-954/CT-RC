function export_camargo_subjects(data_root, out_dir, subject_names)
%EXPORT_CAMARGO_SUBJECTS Export Camargo et al. (2021) MATLAB tables to CSV cache.
%
% Usage:
%   export_camargo_subjects('/path/to/CamargoData', '/path/to/cache_multi', {'AB06','AB07','AB08','AB09'})
%
% Output layout:
%   <out_dir>/AB06/ramp/{emg,ik,conditions}
%   <out_dir>/AB06/treadmill/{emg,conditions}

if nargin < 2 || isempty(data_root) || isempty(out_dir)
    error('Usage: export_camargo_subjects(data_root, out_dir [, subject_names])');
end

entries = dir(fullfile(data_root, 'AB*'));
entries = entries([entries.isdir]);
subjects = sort({entries.name});
if nargin >= 3 && ~isempty(subject_names)
    missing = setdiff(subject_names, subjects);
    if ~isempty(missing)
        error('Missing requested subjects: %s', strjoin(missing, ', '));
    end
    subjects = sort(subject_names);
end
if isempty(subjects)
    error('No AB* subject folders found under %s', data_root);
end

for idx = 1:numel(subjects)
    subject = subjects{idx};
    subject_dir = fullfile(data_root, subject);
    candidates = dir(subject_dir);
    candidates = candidates([candidates.isdir]);
    candidates = candidates(~ismember({candidates.name}, {'.', '..', 'osimxml'}));
    has_modes = arrayfun(@(x) isfolder(fullfile(x.folder, x.name, 'ramp')) && ...
        isfolder(fullfile(x.folder, x.name, 'stair')), candidates);
    candidates = candidates(has_modes);
    if isempty(candidates)
        warning('No locomotion session found for %s; skipping.', subject);
        continue;
    end
    [~, newest] = max([candidates.datenum]);
    session_date = candidates(newest).name;
    subject_root = fullfile(data_root, subject, session_date);
    subject_out = fullfile(out_dir, subject);

    export_mode(subject_root, subject_out, 'ramp', {'emg', 'ik', 'conditions'});
    export_mode(subject_root, subject_out, 'stair', {'emg', 'ik', 'conditions'});
    export_mode(subject_root, subject_out, 'levelground', {'emg', 'ik', 'conditions'});
    export_mode(subject_root, subject_out, 'treadmill', {'emg', 'conditions'});

    manifest = struct();
    manifest.subject = subject;
    manifest.session_date = session_date;
    manifest.created_at = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
    write_text(fullfile(subject_out, 'manifest.json'), jsonencode(manifest, PrettyPrint=true));
    fprintf('Export complete: %s\n', subject_out);
end
end

function export_mode(subject_root, out_dir, mode_name, sensors)
for sensor_idx = 1:numel(sensors)
    sensor = sensors{sensor_idx};
    in_dir = fullfile(subject_root, mode_name, sensor);
    if ~isfolder(in_dir)
        continue;
    end
    files = dir(fullfile(in_dir, '*.mat'));
    sensor_out = fullfile(out_dir, mode_name, sensor);
    if ~isfolder(sensor_out)
        mkdir(sensor_out);
    end
    for file_idx = 1:numel(files)
        in_file = fullfile(files(file_idx).folder, files(file_idx).name);
        [~, trial_id] = fileparts(files(file_idx).name);
        loaded = load(in_file);
        export_loaded_struct(loaded, sensor_out, trial_id, sensor);
    end
end
end

function export_loaded_struct(loaded, sensor_out, trial_id, sensor)
if strcmp(sensor, 'conditions')
    names = fieldnames(loaded);
    meta = struct();
    for idx = 1:numel(names)
        name = names{idx};
        value = loaded.(name);
        if istable(value)
            writetable(value, fullfile(sensor_out, [trial_id '_' name '.csv']));
        else
            meta.(name) = jsonable_value(value);
        end
    end
    write_text(fullfile(sensor_out, [trial_id '_meta.json']), jsonencode(meta, PrettyPrint=true));
    return;
end

if ~isfield(loaded, 'data') || ~istable(loaded.data)
    error('Expected table variable "data" in %s/%s', sensor_out, trial_id);
end
writetable(loaded.data, fullfile(sensor_out, [trial_id '.csv']));
end

function out = jsonable_value(value)
if isstring(value)
    out = cellstr(value);
elseif ischar(value) || iscell(value) || isnumeric(value) || islogical(value)
    out = value;
else
    out = '<unserializable>';
end
end

function write_text(path, text)
parent = fileparts(path);
if ~isfolder(parent)
    mkdir(parent);
end
fid = fopen(path, 'w');
if fid < 0
    error('Could not open %s for writing', path);
end
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s', text);
end
