import java.io.*;
import java.nio.file.*;
import org.apache.tsfile.enums.TSDataType;
import org.apache.tsfile.file.metadata.enums.*;
import org.apache.tsfile.write.schema.MeasurementSchema;

class BaselineFixture {
    public static void main(String[] args) throws Exception {
        Path dir=Path.of(args[0]);
        String stem=args[1], mode=args[2];
        if(mode.equals("gorilla") || mode.equals("plain") || mode.equals("chimp")) {
            TSEncoding encoding=switch(mode) {
                case "gorilla" -> TSEncoding.GORILLA;
                case "plain" -> TSEncoding.PLAIN;
                default -> TSEncoding.CHIMP;
            };
            CompressionType compression=mode.equals("chimp") ? CompressionType.UNCOMPRESSED : CompressionType.LZ4;
            FastPageFixture.write(dir,stem,words->new MeasurementSchema("v",TSDataType.FLOAT,encoding,compression));
        } else if(mode.equals("camel")) {
            FastPageFixture.write(dir,stem,words->{
                float[] values=new float[words.length];
                for(int i=0;i<values.length;++i) values[i]=Float.intBitsToFloat(words[i]);
                var bytes=new ByteArrayOutputStream();
                CamelFloat32.encode(values,bytes);
                return FastPageFixture.custom(words,bytes.toByteArray());
            });
        } else if(mode.equals("body")) {
            try(var data=new DataInputStream(new BufferedInputStream(Files.newInputStream(Path.of(args[3]))))) {
                FastPageFixture.write(dir,stem,words->FastPageFixture.custom(words,FastPageFixture.nextBody(data)));
                if(data.read()!=-1) throw new IOException("Trailing encoded pages");
            }
        } else throw new IllegalArgumentException("Unknown writer mode");
    }
}
