import Header from "./Header";

export default function MainLayout({ healthStatus, onRefreshHealth, children }) {
  return (
    <div className="flex min-h-screen flex-col bg-gradient-to-b from-[#061224] via-[#0a192f] to-[#061224] text-white">
      <Header healthStatus={healthStatus} onRefreshHealth={onRefreshHealth} />
      <main className="flex-1 p-4 sm:p-6">
        <div className="mx-auto max-w-6xl">{children}</div>
      </main>
    </div>
  );
}
