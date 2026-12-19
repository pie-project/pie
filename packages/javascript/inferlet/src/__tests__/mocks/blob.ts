// `pie:inferlet/blob`: a blob holding its bytes, as `fromBytes` makes one.
export class Blob {
  constructor(readonly data: Uint8Array = new Uint8Array()) {}
  static fromBytes(data: Uint8Array, _contentType: string) {
    return new Blob(data);
  }
  bytes() {
    return this.data;
  }
}
