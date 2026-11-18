const dbName = process.env.MONGO_INITDB_DATABASE || "board2vec";
const appUser = process.env.MONGO_APP_USERNAME || "board2vec_user";
const appPassword = process.env.MONGO_APP_PASSWORD || "board2vec_password";

const targetDb = db.getSiblingDB(dbName);

targetDb.createUser({
  user: appUser,
  pwd: appPassword,
  roles: [{ role: "readWrite", db: dbName }],
});
