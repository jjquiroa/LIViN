namespace PromptCurator.Domain;

public sealed record StageResult(string Stage, long SourceLine, string RecordId, string PayloadJson);
public sealed record UploadState(int NextShardNumber, long LastUploadedSourceLine);
public sealed record UploadRow(long SourceLine, string PayloadJson);
