import java.io.*;
import java.nio.file.*;
import java.util.*;
import org.apache.tsfile.encoding.encoder.Encoder;
import org.apache.tsfile.enums.TSDataType;
import org.apache.tsfile.file.header.PageHeader;
import org.apache.tsfile.file.metadata.IDeviceID;
import org.apache.tsfile.file.metadata.enums.*;
import org.apache.tsfile.read.TsFileSequenceReader;
import org.apache.tsfile.write.TsFileWriter;
import org.apache.tsfile.write.record.Tablet;
import org.apache.tsfile.write.schema.*;

class FastPageFixture {
    static int little(DataInputStream in) throws IOException {
        return Integer.reverseBytes(in.readInt());
    }

    static class BodyEncoder extends Encoder {
        final int[] words;
        final byte[] body;
        int used = 0;
        BodyEncoder(int[] words, byte[] body) {
            super(TSEncoding.PLAIN);
            this.words = words;
            this.body = body;
        }
        @Override public void encode(float value, ByteArrayOutputStream output) {
            if (used == words.length || Float.floatToRawIntBits(value) != words[used++])
                throw new IllegalArgumentException("Source value mismatch");
        }
        @Override public int getOneItemMaxSize() { return 8; }
        @Override public long getMaxByteSize() { return 8L * used + 64; }
        @Override public void flush(ByteArrayOutputStream output) throws IOException {
            if (used == 0) return;
            if (used != words.length) throw new IOException("Unexpected page split");
            output.write(body);
            used = 0;
        }
    }

    static String device(int page) { return String.format(Locale.ROOT,"root.samples.d%04d",page); }

    interface SchemaProvider { MeasurementSchema create(int[] words) throws IOException; }

    static MeasurementSchema custom(int[] words, byte[] body) {
        return new MeasurementSchema("v",TSDataType.FLOAT,TSEncoding.PLAIN,CompressionType.UNCOMPRESSED) {
            @Override public Encoder getValueEncoder() { return new BodyEncoder(words,body); }
        };
    }

    static byte[] nextBody(DataInputStream encoded) throws IOException {
        int size=little(encoded);
        byte[] body=encoded.readNBytes(size);
        if (body.length!=size) throw new EOFException("Truncated body");
        return body;
    }

    static void write(Path dir, String stem, SchemaProvider provider) throws Exception {
        Path tsfile = dir.resolve(stem+".tsfile");
        int pages;
        try (var source = new DataInputStream(new BufferedInputStream(Files.newInputStream(dir.resolve("source"))));
             var writer = new TsFileWriter(tsfile.toFile())) {
            pages = little(source);
            for (int id = 0; id < pages; ++id) {
                int n = little(source);
                long[] times = new long[n];
                int[] words = new int[n];
                for (int i = 0; i < n; ++i) times[i] = Long.reverseBytes(source.readLong());
                for (int i = 0; i < n; ++i) words[i] = little(source);
                MeasurementSchema schema = provider.create(words);
                List<IMeasurementSchema> schemas = List.of(schema);
                String device = device(id);
                writer.registerAlignedTimeseries(device,schemas);
                var tablet = new Tablet(device,schemas,n);
                for (int i = 0; i < n; ++i) {
                    tablet.addTimestamp(i,times[i]);
                    tablet.addValue(i,0,Float.intBitsToFloat(words[i]));
                }
                writer.writeAligned(tablet);
                writer.flush();
            }
            if (source.read() != -1) throw new IOException("Trailing data");
        }
        try (var reader = new TsFileSequenceReader(tsfile.toString());
             var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(dir.resolve(stem+".idx"))))) {
            for (int id = 0; id < pages; ++id) {
                var chunks = reader.getChunkMetadataList(IDeviceID.Factory.DEFAULT_FACTORY.create(device(id)),"v",false);
                if (chunks.size() != 1) throw new IOException("Expected one chunk");
                var metadata = chunks.get(0);
                var chunk = reader.readMemChunk(metadata);
                if ((chunk.getHeader().getChunkType() & 63) != 5) throw new IOException("Unexpected page split");
                var data = chunk.getData();
                var hdr = PageHeader.deserializeFrom(data,metadata.getStatistics());
                if (hdr.getCompressedSize() != data.remaining()) throw new IOException("Wrong page extent");
                long offset = metadata.getOffsetOfChunkHeader() + chunk.getHeader().getSerializedSize() + data.position();
                out.writeLong(Long.reverseBytes(offset));
                out.writeInt(Integer.reverseBytes(data.remaining()));
                out.writeInt(Integer.reverseBytes(hdr.getUncompressedSize()));
            }
        }
    }

    public static void main(String[] args) throws Exception {
        Path dir = Path.of(args[0]);
        try(var encoded=new DataInputStream(new BufferedInputStream(Files.newInputStream(dir.resolve("bodies"))))) {
            write(dir,"full",words -> custom(words,nextBody(encoded)));
            if(encoded.read()!=-1) throw new IOException("Trailing encoded pages");
        }
    }
}
